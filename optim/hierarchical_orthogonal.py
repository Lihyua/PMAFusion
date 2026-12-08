"""Orthogonal-Proximal Online Evolution (HASOP-Prox).

Implements the optimized PMAFusion methodology (Eq. 51-64, Algorithm 3):

  Online evolution updates ONLY fusion-functional parameters
  phi = {memory, decay, alpha, residual}; encoders are frozen by default.

  For each online group l:
    - drift detection from gradient stats, loss spike, memory prediction error,
      and gradient/history conflict eta (Eq. 52-56);
    - reliable RAW-gradient history written to a circular buffer only when the
      sample is reliable (q_t > tau_q), refreshed to an orthonormal basis U_l
      via incremental QR with adaptive rank K_l (Eq. 57-60);
    - closed-form orthogonal-proximal update anchored to the offline params phi0
      (Eq. 61-64):
        v_l   = g_l + mu_l (phi_l - phi0_l)
        Δ_l   = -lr/(1+lr*mu_l) * (I - U_l U_l^T) v_l    if drift,
        Δ_l   = -lr/(1+lr*mu_l) * v_l                    otherwise.

No standard optimizer.step() touches frozen encoder parameters in online mode.
"""

import math
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple

import torch
from torch.optim.optimizer import Optimizer


# Parameter-name -> online group routing. Order matters: `decay_` is checked
# before `memory` because decay parameters live inside the memory module.
def classify_param(name: str) -> Optional[str]:
    """Map a parameter name to an online group, or None for encoder/frozen.

    Returns one of {'memory','decay','alpha','residual'} or None.
    """
    n = name.lower()
    if n.startswith('ir_encoder') or n.startswith('vis_encoder'):
        return None  # encoder — frozen / offline-only
    if 'decay_' in n or n.endswith('.decay') or 'gate' in n or 'consolidation' in n or 'lambda' in n:
        return 'decay'
    if 'residual_head' in n or 'detail_net' in n or 'residual' in n:
        return 'residual'
    if 'alpha_net' in n or 'alpha' in n:
        return 'alpha'
    if ('memory' in n or 'mam' in n or '_q_proj' in n or '_k_proj' in n
            or '_v_proj' in n or '_o_proj' in n or 'query_proj' in n
            or 'key_proj' in n or 'value_proj' in n or 'out_proj' in n):
        return 'memory'
    # Fallback: treat unknown fusion params as alpha (still online, never encoder)
    return 'alpha'


@dataclass
class OnlineGroupState:
    """Per-group state for orthogonal-proximal online evolution."""

    name: str
    param_indices: List[int] = field(default_factory=list)
    param_shapes: List[torch.Size] = field(default_factory=list)
    param_numels: List[int] = field(default_factory=list)
    total_dim: int = 0

    # Proximal anchor phi0 (detached offline params), flat
    anchor: Optional[torch.Tensor] = None

    # History subspace
    subspace_basis: Optional[torch.Tensor] = None   # U_l: [D_l, K_valid]
    grad_history: Optional[torch.Tensor] = None      # H_l: [D_l, K_max]
    history_ptr: int = 0
    current_k: int = 4

    # Per-group config
    k_min: int = 2
    k_max: int = 16
    mu: float = 5e-4
    lr_scale: float = 1.0
    tau_grad: float = 1.5
    tau_eta: float = 0.3

    # Gradient-norm EMA stats (Eq. 53)
    grad_norm_ema: float = 0.0
    grad_var_ema: float = 1.0

    # Diagnostics
    is_drifting: bool = False
    d_grad: float = 0.0
    eta: float = 0.0
    proj_grad_norm: float = 0.0
    prox_norm: float = 0.0
    drift_from_anchor: float = 0.0
    n_steps: int = 0


class OrthogonalProximalHASOP(Optimizer):
    """Orthogonal-Proximal online evolution optimizer (HASOP-Prox)."""

    def __init__(
        self,
        named_params: List[Tuple[str, torch.nn.Parameter]],
        lr: float = 2e-4,
        online_freeze_encoders: bool = True,
        online_update_fusion_only: bool = True,
        allow_encoder_last_block_online: bool = False,
        encoder_online_lr_scale: float = 0.05,
        k_min: int = 2,
        k_max: int = 16,
        subspace_refresh_interval: int = 3,
        tau_eta_high: float = 0.3,
        tau_eta_low: float = 0.1,
        tau_mem: float = 0.5,
        tau_loss: float = 0.5,
        tau_q: float = 0.3,
        tau_grad_default: float = 1.5,
        history_ema_alpha: float = 0.99,
        warmup_steps: int = 20,
        drift_ema_alpha: float = 0.95,
        loss_ema_alpha: float = 0.98,
        prox_mu_memory: float = 2e-4,
        prox_mu_decay: float = 2e-4,
        prox_mu_alpha: float = 8e-4,
        prox_mu_residual: float = 8e-4,
        reliability_coeffs: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        group_config: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.lr: float = lr
        self.online_freeze_encoders: bool = online_freeze_encoders
        self.subspace_refresh_interval: int = subspace_refresh_interval
        self.tau_eta_high: float = tau_eta_high
        self.tau_eta_low: float = tau_eta_low
        self.tau_mem: float = tau_mem
        self.tau_loss: float = tau_loss
        self.tau_q: float = tau_q
        self.history_ema_alpha: float = history_ema_alpha
        self.warmup_steps: int = warmup_steps
        self.drift_ema_alpha: float = drift_ema_alpha
        self.loss_ema_alpha: float = loss_ema_alpha
        self.a_rel, self.b_rel, self.c_rel = reliability_coeffs
        self.eps: float = 1e-8

        # Streaming signals fed externally each step
        self._current_loss: float = 0.0
        self._loss_ema: float = 0.0
        self._first_loss: bool = False
        self._memory_error: float = 0.0
        self._loss_content: float = 0.0
        self._loss_phys_temp: float = 0.0
        self.step_count: int = 0

        all_params: List[torch.nn.Parameter] = []
        param_names: List[str] = []
        for name, p in named_params:
            all_params.append(p)
            param_names.append(name)

        super().__init__(all_params, dict(lr=lr))
        self._all_params: List[torch.nn.Parameter] = all_params
        self._param_names: List[str] = param_names

        # Default per-group mu / thresholds (Eq. 51, §5.3)
        mu_map = {
            'memory': prox_mu_memory, 'decay': prox_mu_decay,
            'alpha': prox_mu_alpha, 'residual': prox_mu_residual,
        }
        self.group_states: Dict[str, OnlineGroupState] = {}
        for gname, mu in mu_map.items():
            cfg = (group_config or {}).get(gname, {})
            st = OnlineGroupState(
                name=gname, mu=cfg.get('mu', mu),
                k_min=cfg.get('k_min', k_min), k_max=cfg.get('k_max', k_max),
                tau_grad=cfg.get('tau_grad', tau_grad_default),
                tau_eta=cfg.get('tau_eta', tau_eta_high),
            )
            st.current_k = (st.k_min + st.k_max) // 2
            self.group_states[gname] = st

        self._build_groups(
            online_freeze_encoders, allow_encoder_last_block_online,
            encoder_online_lr_scale, k_min, k_max, tau_grad_default, tau_eta_high,
        )
        self.reset_anchor()

    def _build_groups(
        self, freeze_enc: bool, allow_last_block: bool, enc_lr_scale: float,
        k_min: int, k_max: int, tau_grad: float, tau_eta: float,
    ) -> None:
        """Route parameters to online groups; freeze encoders per config (§2.7.1)."""
        enc_max_idx = {'ir_encoder': -1, 'vis_encoder': -1}
        for name in self._param_names:
            for pref in enc_max_idx:
                if name.startswith(pref + '.'):
                    tok = name[len(pref) + 1:].split('.')[0]
                    if tok.isdigit():
                        enc_max_idx[pref] = max(enc_max_idx[pref], int(tok))

        for idx, (name, p) in enumerate(zip(self._param_names, self._all_params)):
            group = classify_param(name)
            if group is None:
                enc_pref = 'ir_encoder' if name.startswith('ir_encoder') else 'vis_encoder'
                tok = name[len(enc_pref) + 1:].split('.')[0] if name.startswith(enc_pref + '.') else ''
                is_last = tok.isdigit() and int(tok) == enc_max_idx[enc_pref]
                if freeze_enc and not (allow_last_block and is_last):
                    p.requires_grad_(False)  # frozen encoder
                    continue
                if enc_pref not in self.group_states:
                    st = OnlineGroupState(
                        name=enc_pref, mu=0.0, k_min=k_min, k_max=k_max,
                        tau_grad=tau_grad, tau_eta=tau_eta,
                        lr_scale=(enc_lr_scale if freeze_enc else 1.0),
                    )
                    st.current_k = (st.k_min + st.k_max) // 2
                    self.group_states[enc_pref] = st
                self._assign(enc_pref, idx, p)
            else:
                self._assign(group, idx, p)

        self.group_states = {k: v for k, v in self.group_states.items() if v.total_dim > 0}

    def _assign(self, gname: str, idx: int, p: torch.nn.Parameter) -> None:
        st = self.group_states[gname]
        st.param_indices.append(idx)
        st.param_shapes.append(p.shape)
        st.param_numels.append(p.numel())
        st.total_dim += p.numel()

    def reset_anchor(self) -> None:
        """Store the detached offline anchor phi0 for every online group (Eq. 62).

        Call AFTER loading pretrained/checkpoint weights so the proximal term
        anchors to the offline solution, not random init.
        """
        for st in self.group_states.values():
            if st.total_dim > 0:
                st.anchor = self._flatten_params(st).detach().clone()

    def reset_online_state(self) -> None:
        """Clear history subspaces and streaming stats (e.g., a new experiment)."""
        for st in self.group_states.values():
            st.subspace_basis = None
            st.grad_history = None
            st.history_ptr = 0
            st.current_k = (st.k_min + st.k_max) // 2
            st.grad_norm_ema = 0.0
            st.grad_var_ema = 1.0
            st.n_steps = 0
        self._loss_ema = 0.0
        self._first_loss = False

    def _flatten_params(self, st: OnlineGroupState) -> torch.Tensor:
        pieces = [self._all_params[i].data.view(-1) for i in st.param_indices]
        return torch.cat(pieces, dim=0) if pieces else torch.zeros(1)

    def _flatten_grads(self, st: OnlineGroupState) -> torch.Tensor:
        pieces = []
        for i, idx in enumerate(st.param_indices):
            p = self._all_params[idx]
            if p.grad is not None:
                pieces.append(p.grad.data.view(-1))
            else:
                pieces.append(torch.zeros(st.param_numels[i], device=p.device, dtype=p.dtype))
        return torch.cat(pieces, dim=0)

    def set_current_loss(self, loss_value: float) -> None:
        """Feed total loss for loss-spike drift (Eq. 54)."""
        self._current_loss = float(loss_value)

    def set_memory_error(self, mem_err: float) -> None:
        """Feed MAM mean prediction error for memory drift (Eq. 52)."""
        self._memory_error = float(mem_err)

    def set_loss_components(self, loss_dict: Dict[str, float]) -> None:
        """Feed loss components for the reliability score q_t (Eq. 57)."""
        self._loss_content = float(loss_dict.get('loss_content', 0.0))
        self._loss_phys_temp = float(loss_dict.get('loss_phys_temp', 0.0))

    def _compute_drift_grad(self, st: OnlineGroupState, g: torch.Tensor) -> float:
        """Standardized gradient-norm deviation from its EMA (Eq. 53)."""
        gn = g.norm().item()
        a = self.drift_ema_alpha
        if st.n_steps < self.warmup_steps:
            st.grad_norm_ema = a * st.grad_norm_ema + (1 - a) * gn
            st.grad_var_ema = a * st.grad_var_ema + (1 - a) * (gn - st.grad_norm_ema) ** 2
            return 0.0
        d = abs(gn - st.grad_norm_ema) / math.sqrt(st.grad_var_ema + self.eps)
        st.grad_norm_ema = a * st.grad_norm_ema + (1 - a) * gn
        st.grad_var_ema = a * st.grad_var_ema + (1 - a) * (gn - st.grad_norm_ema) ** 2
        return d

    def _reliability(self) -> float:
        """Sample reliability q_t = exp(-a*L_content - b*L_phys - c*E_mem) (Eq. 57)."""
        z = (self.a_rel * self._loss_content
             + self.b_rel * self._loss_phys_temp
             + self.c_rel * self._memory_error)
        return math.exp(-z)

    @staticmethod
    def _project_orthogonal(g: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        """(I - U U^T) g — project onto orthogonal complement of history subspace."""
        return g - torch.mv(U, torch.mv(U.t(), g))

    def _accumulate_history(self, st: OnlineGroupState, g: torch.Tensor) -> None:
        """Write RAW gradient to circular history buffer via EMA (Eq. 58)."""
        if st.grad_history is None:
            st.grad_history = torch.zeros(st.total_dim, st.k_max, device=g.device, dtype=g.dtype)
        col = st.history_ptr % st.k_max
        a = self.history_ema_alpha
        st.grad_history[:, col] = a * st.grad_history[:, col] + (1 - a) * g
        st.history_ptr += 1

    def _refresh_subspace(self, st: OnlineGroupState) -> None:
        """Incremental reduced-QR refresh of the basis U_l with rank filtering (Eq. 59)."""
        if st.grad_history is None or st.history_ptr < st.k_min:
            return
        n_cols = min(st.current_k, st.k_max, st.history_ptr)
        H = st.grad_history[:, :n_cols]
        Q, R = torch.linalg.qr(H, mode='reduced')
        valid = torch.abs(torch.diag(R)) > 1e-7
        st.subspace_basis = Q[:, valid].contiguous() if valid.any() else None

    def _update_rank(self, st: OnlineGroupState) -> None:
        """Adaptive subspace rank by conflict eta (Eq. 60)."""
        if st.eta > self.tau_eta_high:
            st.current_k = min(st.current_k + 1, st.k_max)
        elif st.eta < self.tau_eta_low:
            st.current_k = max(st.current_k - 1, st.k_min)

    @torch.no_grad()
    def step(self, closure=None) -> Optional[torch.Tensor]:
        """One orthogonal-proximal online evolution step (Algorithm 3)."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.step_count += 1

        # Global loss-spike drift (Eq. 54), computed once against the prior EMA
        L = self._current_loss
        if not self._first_loss:
            self._loss_ema = L
            self._first_loss = True
            d_loss = 0.0
        else:
            d_loss = max(0.0, L - self._loss_ema) / (self._loss_ema + self.eps)
            self._loss_ema = self.loss_ema_alpha * self._loss_ema + (1 - self.loss_ema_alpha) * L

        q = self._reliability()
        d_mem = self._memory_error

        for st in self.group_states.values():
            if st.total_dim == 0:
                continue
            g = self._flatten_grads(st)  # [D_l]

            # --- Drift signals (Eq. 52-56) ---
            st.d_grad = self._compute_drift_grad(st, g)
            if st.subspace_basis is not None:
                gn = g.norm().item()
                st.eta = (torch.mv(st.subspace_basis.t(), g).norm().item() / (gn + self.eps)) if gn > 0 else 0.0
            else:
                st.eta = 0.0
            warming = st.n_steps < self.warmup_steps
            st.is_drifting = (not warming) and (
                st.d_grad > st.tau_grad or d_loss > self.tau_loss
                or d_mem > self.tau_mem or st.eta > st.tau_eta
            )

            # --- Reliable RAW-gradient history write (Eq. 57-58) ---
            if q > self.tau_q:
                self._accumulate_history(st, g)

            # --- Periodic rank update + QR refresh (Eq. 59-60) ---
            st.n_steps += 1
            if st.n_steps % self.subspace_refresh_interval == 0 and st.history_ptr >= st.k_min:
                self._update_rank(st)
                self._refresh_subspace(st)

            # --- Closed-form orthogonal-proximal update (Eq. 61-64) ---
            lr = self.lr * st.lr_scale
            mu = st.mu
            if st.anchor is not None and mu > 0.0:
                prox = mu * (self._flatten_params(st) - st.anchor)
                v = g + prox
                st.prox_norm = prox.norm().item()
            else:
                v = g
                st.prox_norm = 0.0
            coef = lr / (1.0 + lr * mu)
            if st.is_drifting and st.subspace_basis is not None:
                v = self._project_orthogonal(v, st.subspace_basis)
            delta = -coef * v
            st.proj_grad_norm = v.norm().item()
            self._apply_delta(st, delta)

            if st.anchor is not None:
                st.drift_from_anchor = (self._flatten_params(st) - st.anchor).norm().item()

        return loss

    def _apply_delta(self, st: OnlineGroupState, delta: torch.Tensor) -> None:
        """Unflatten delta and add to the group's parameters in-place."""
        offset = 0
        for i, idx in enumerate(st.param_indices):
            p = self._all_params[idx]
            numel = st.param_numels[i]
            p.data.add_(delta[offset:offset + numel].view(st.param_shapes[i]))
            offset += numel

    def get_summary(self) -> Dict[str, float]:
        """Compact stats for logging."""
        n_drift = sum(1 for s in self.group_states.values() if s.is_drifting)
        total_k = sum(s.current_k for s in self.group_states.values())
        max_drift = max((s.d_grad for s in self.group_states.values()), default=0.0)
        return {
            'n_active_groups': float(n_drift),
            'n_groups': float(len(self.group_states)),
            'total_k': float(total_k),
            'max_drift': max_drift,
            'reliability_q': self._reliability(),
            'memory_error': self._memory_error,
        }

    def get_drift_stats(self) -> Dict[str, Dict[str, float]]:
        """Per-group diagnostics (drift flags, eta, K, norms, anchor drift)."""
        return {
            name: {
                'd_grad': s.d_grad, 'eta': s.eta, 'is_drifting': float(s.is_drifting),
                'current_k': float(s.current_k), 'proj_grad_norm': s.proj_grad_norm,
                'prox_norm': s.prox_norm, 'drift_from_anchor': s.drift_from_anchor,
            }
            for name, s in self.group_states.items()
        }

    def online_state_dict(self) -> Dict[str, Any]:
        """Serialize online evolution state for checkpoint resume."""
        return {
            'step_count': self.step_count,
            'loss_ema': self._loss_ema,
            'first_loss': self._first_loss,
            'groups': {
                name: {
                    'anchor': s.anchor, 'subspace_basis': s.subspace_basis,
                    'grad_history': s.grad_history, 'history_ptr': s.history_ptr,
                    'current_k': s.current_k, 'grad_norm_ema': s.grad_norm_ema,
                    'grad_var_ema': s.grad_var_ema, 'n_steps': s.n_steps,
                }
                for name, s in self.group_states.items()
            },
        }

    def load_online_state(self, state: Dict[str, Any]) -> None:
        """Restore online evolution state from checkpoint."""
        self.step_count = state.get('step_count', 0)
        self._loss_ema = state.get('loss_ema', 0.0)
        self._first_loss = state.get('first_loss', False)
        for name, gs in state.get('groups', {}).items():
            if name in self.group_states:
                s = self.group_states[name]
                s.anchor = gs.get('anchor')
                s.subspace_basis = gs.get('subspace_basis')
                s.grad_history = gs.get('grad_history')
                s.history_ptr = gs.get('history_ptr', 0)
                s.current_k = gs.get('current_k', s.current_k)
                s.grad_norm_ema = gs.get('grad_norm_ema', 0.0)
                s.grad_var_ema = gs.get('grad_var_ema', 1.0)
                s.n_steps = gs.get('n_steps', 0)
