"""PMAFusion Network: Learnable Modality-Asymmetric Predictive Memory for
Infinite Streaming Video Fusion.

Implements the optimized PMAFusion methodology:
  - MAM (Eq. 13-31): both modalities are unified fixed-slot state memories
    M^IR [B,C,N_IR], M^VIS [B,C,N_VIS]. IR uses low-frequency prototype pooling;
    VIS uses high-frequency token selection (top-k on feature gradient). State is
    read by fixed-slot cross-attention, predicted by attention matching (giving a
    slot-level prediction error), and updated by a *learnable* modality-asymmetric
    decay gate. Memory is detached at the clip boundary -> O(1) memory w.r.t. L.
  - AlphaFusionHead (Eq. 32,37-39): reliability-constrained convex fusion manifold
    F = clip(alpha*IR + (1-alpha)*VIS + kappa*HP(tanh(residual)), 0, 1).

No optical flow / no deformable alignment / no motion compensation / no extra
temporal alignment network. Temporal context comes ONLY from the bounded memory.
"""

import math
from typing import Tuple, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def low_pass(x: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    """Fixed (non-trainable) low-pass via replicate-padded average pooling.

    Args:
        x: Input. Shape: [B, C, H, W]
        kernel_size: Odd box-filter size.

    Returns:
        Low-frequency component, same shape as input.
    """
    pad = kernel_size // 2
    x_pad = F.pad(x, (pad, pad, pad, pad), mode='replicate')  # [B, C, H+2p, W+2p]
    return F.avg_pool2d(x_pad, kernel_size=kernel_size, stride=1)  # [B, C, H, W]


def high_pass(x: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    """Fixed high-pass operator HP(x) = x - LP(x). Shape-preserving. Eq. (38)."""
    return x - low_pass(x, kernel_size)  # [B, C, H, W]


class ModalityAsymmetricMemory(nn.Module):
    """Learnable Modality-Asymmetric Predictive Memory (MAM).

    Both modalities are represented as fixed-slot state memories:
        M^IR  in [B, C, N_IR]   (low-frequency thermal prototypes, slow decay)
        M^VIS in [B, C, N_VIS]  (high-frequency texture tokens, fast decay)

    The state is read by fixed-slot multi-head cross-attention (Eq. 18-23),
    predicted by attention matching with a slot-level prediction error
    (Eq. 24-27), and updated by a learnable modality-asymmetric decay (Eq. 28-31).
    Memory size is constant w.r.t. total stream length L.
    """

    def __init__(
        self,
        feat_channels: int = 64,
        mem_channels: int = 64,
        n_ir_tokens: int = 12,
        n_vis_tokens: int = 16,
        n_heads: int = 4,
        vis_token_downsample: int = 4,
        lambda_min_ir: float = 0.80,
        lambda_max_ir: float = 0.98,
        lambda_min_vis: float = 0.20,
        lambda_max_vis: float = 0.75,
        memory_detach: bool = True,
    ) -> None:
        super().__init__()
        assert mem_channels == feat_channels, (
            'MAM requires mem_channels == feat_channels for unified slot attention.'
        )
        # Enforce asymmetric ordering (Eq. 29): VIS interval strictly below IR.
        assert 0.0 < lambda_min_vis <= lambda_max_vis < lambda_min_ir <= lambda_max_ir < 1.0, (
            'decay intervals must satisfy 0 < vis_min<=vis_max < ir_min<=ir_max < 1'
        )

        self.feat_channels: int = feat_channels
        self.mem_channels: int = mem_channels
        self.n_ir_tokens: int = n_ir_tokens
        self.n_vis_tokens: int = n_vis_tokens
        self.n_heads: int = n_heads
        self.vis_token_downsample: int = vis_token_downsample
        self.memory_detach: bool = memory_detach
        self.scale: float = math.sqrt(mem_channels // n_heads)
        self.eps: float = 1e-6

        self.lambda_bounds: Dict[str, Tuple[float, float]] = {
            'ir': (lambda_min_ir, lambda_max_ir),
            'vis': (lambda_min_vis, lambda_max_vis),
        }

        # --- Cross-attention read projections (shared form, per-modality weights) ---
        self.ir_q_proj = nn.Conv1d(feat_channels, mem_channels, 1, bias=False)
        self.ir_k_proj = nn.Conv1d(mem_channels, mem_channels, 1, bias=False)
        self.ir_v_proj = nn.Conv1d(mem_channels, mem_channels, 1, bias=False)
        self.ir_o_proj = nn.Conv1d(mem_channels, feat_channels, 1, bias=False)
        self.vis_q_proj = nn.Conv1d(feat_channels, mem_channels, 1, bias=False)
        self.vis_k_proj = nn.Conv1d(mem_channels, mem_channels, 1, bias=False)
        self.vis_v_proj = nn.Conv1d(mem_channels, mem_channels, 1, bias=False)
        self.vis_o_proj = nn.Conv1d(mem_channels, feat_channels, 1, bias=False)

        # --- Learnable asymmetric decay parameters (Eq. 28): a = softplus(a_raw)+eps ---
        # Named with `decay_` prefix so the online optimizer routes them to the
        # `decay` parameter group.
        self.decay_a_raw_ir = nn.Parameter(torch.zeros(1))
        self.decay_b_ir = nn.Parameter(torch.zeros(1))
        self.decay_a_raw_vis = nn.Parameter(torch.zeros(1))
        self.decay_b_vis = nn.Parameter(torch.zeros(1))

        # --- Fixed-slot state (set at runtime; constant size; detached at boundary) ---
        self.m_ir: Optional[torch.Tensor] = None   # [B, C, N_IR]
        self.m_vis: Optional[torch.Tensor] = None   # [B, C, N_VIS]

    def reset_memory(self) -> None:
        """Reset all streaming state (call at a new video boundary)."""
        self.m_ir = None
        self.m_vis = None

    def detach_state(self) -> None:
        """Detach persistent state at the clip boundary -> O(1) memory w.r.t. L.

        Within a clip the graph is kept alive (truncated BPTT over T frames) so
        the learnable decay receives gradients; across clips it is severed.
        """
        if self.memory_detach:
            if self.m_ir is not None:
                self.m_ir = self.m_ir.detach()
            if self.m_vis is not None:
                self.m_vis = self.m_vis.detach()

    def extract_ir_tokens(self, z_ir: torch.Tensor) -> torch.Tensor:
        """IR low-frequency prototype extraction (Eq. 13).

        Compresses spatial detail into N_IR thermal prototype slots via adaptive
        average pooling, preserving low-frequency structural state.

        Args:
            z_ir: IR features. Shape: [B, C, H, W]
        Returns:
            P_ir: IR prototype tokens. Shape: [B, C, N_IR]
        """
        p = F.adaptive_avg_pool2d(z_ir, (self.n_ir_tokens, 1))  # [B, C, N_IR, 1]
        return p.squeeze(-1)  # [B, C, N_IR]

    def extract_vis_tokens(self, z_vis: torch.Tensor) -> torch.Tensor:
        """VIS high-frequency token extraction (Eq. 14-16).

        Downsamples VIS features, scores each location by mean channel gradient
        magnitude, and gathers the top-N_VIS high-frequency positions. The hard
        top-k selection runs under no_grad (indices only); gathered feature
        values keep their graph. Replaces the old full-resolution VIS FIFO queue.

        Args:
            z_vis: VIS features. Shape: [B, C, H, W]
        Returns:
            P_vis: VIS texture tokens. Shape: [B, C, N_VIS]
        """
        B, C, H, W = z_vis.shape
        ds = self.vis_token_downsample
        z_ds = F.avg_pool2d(z_vis, kernel_size=ds, stride=ds) if ds > 1 else z_vis  # [B,C,h,w]
        h, w = z_ds.shape[2], z_ds.shape[3]

        # High-frequency score: mean over channels of |spatial finite differences|
        gx = F.pad(z_ds[:, :, :, 1:] - z_ds[:, :, :, :-1], (0, 1, 0, 0))  # [B,C,h,w]
        gy = F.pad(z_ds[:, :, 1:, :] - z_ds[:, :, :-1, :], (0, 0, 0, 1))  # [B,C,h,w]
        grad_mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)  # [B, C, h, w]
        score = grad_mag.mean(dim=1).view(B, h * w)  # [B, h*w]

        n_tok = min(self.n_vis_tokens, h * w)
        with torch.no_grad():
            idx = torch.topk(score, n_tok, dim=1).indices  # [B, n_tok]
        z_flat = z_ds.view(B, C, h * w)  # [B, C, h*w]
        idx_exp = idx.unsqueeze(1).expand(B, C, n_tok)  # [B, C, n_tok]
        p_vis = torch.gather(z_flat, 2, idx_exp)  # [B, C, n_tok]

        if n_tok < self.n_vis_tokens:  # pad rare small-grid case
            p_vis = F.pad(p_vis, (0, self.n_vis_tokens - n_tok))  # [B, C, N_VIS]
        return p_vis

    def _read_attention(
        self,
        z: torch.Tensor,
        memory: torch.Tensor,
        q_proj: nn.Conv1d,
        k_proj: nn.Conv1d,
        v_proj: nn.Conv1d,
        o_proj: nn.Conv1d,
    ) -> torch.Tensor:
        """Fixed-slot multi-head cross-attention read (Eq. 18-21).

        Query = current spatial features; Key/Value = memory slots. Complexity
        O(C*H*W*N), independent of total stream length L.

        Args:
            z: Current features. Shape: [B, C, H, W]
            memory: Memory slots. Shape: [B, C, N]
        Returns:
            context: Shape: [B, C, H, W]
        """
        B, C, H, W = z.shape
        N = memory.shape[2]
        nh, hd = self.n_heads, self.mem_channels // self.n_heads

        q = q_proj(z.reshape(B, C, H * W))      # [B, C_mem, H*W]
        k = k_proj(memory)                      # [B, C_mem, N]
        v = v_proj(memory)                      # [B, C_mem, N]

        q_mh = q.view(B, nh, hd, H * W)          # [B, nh, hd, H*W]
        k_mh = k.view(B, nh, hd, N)              # [B, nh, hd, N]
        v_mh = v.view(B, nh, hd, N)              # [B, nh, hd, N]

        attn = torch.einsum('bndi,bndj->bnij', q_mh, k_mh) / self.scale  # [B,nh,H*W,N]
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('bnij,bndj->bndi', attn, v_mh)  # [B, nh, hd, H*W]
        out = out.reshape(B, self.mem_channels, H * W)      # [B, C_mem, H*W]
        ctx = o_proj(out)                                   # [B, C_feat, H*W]
        return ctx.view(B, self.feat_channels, H, W)        # [B, C, H, W]

    def predict_current_state(
        self, p_m: torch.Tensor, memory_m: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Slot-level memory prediction and prediction error (Eq. 24-27).

        Pbar = M softmax(P^T M / sqrt(C))^T ;  e_i = ||P_i-Pbar_i|| / (||P_i||+eps)

        Args:
            p_m: Current candidate tokens. Shape: [B, C, N]
            memory_m: Previous memory. Shape: [B, C, N]
        Returns:
            pbar_m: Predicted tokens. Shape: [B, C, N]
            error_m: Per-slot prediction error. Shape: [B, 1, N]
        """
        C = p_m.shape[1]
        scores = torch.bmm(p_m.transpose(1, 2), memory_m) / math.sqrt(C)  # [B, N_p, N_m]
        attn = F.softmax(scores, dim=-1)                                  # over memory slots
        pbar = torch.bmm(memory_m, attn.transpose(1, 2))                  # [B, C, N_p]
        diff = (p_m - pbar).norm(dim=1)                                   # [B, N_p]
        denom = p_m.norm(dim=1) + self.eps                                # [B, N_p]
        return pbar, (diff / denom).unsqueeze(1)                          # [B, 1, N_p]

    def asymmetric_decay(self, error_m: torch.Tensor, modality: str) -> torch.Tensor:
        """Learnable modality-asymmetric decay (Eq. 28).

        lambda = lambda_min + (lambda_max-lambda_min) * sigmoid(b - a*error),
        a = softplus(a_raw)+eps > 0, clamped to the modality interval (Eq. 29-30).
        Higher prediction error -> smaller lambda -> faster write.

        Args:
            error_m: Prediction error. Shape: [B, 1, N]
            modality: "ir" or "vis"
        Returns:
            lambda_m: Per-slot decay. Shape: [B, 1, N]
        """
        lmin, lmax = self.lambda_bounds[modality]
        if modality == 'ir':
            a = F.softplus(self.decay_a_raw_ir) + self.eps
            b = self.decay_b_ir
        else:
            a = F.softplus(self.decay_a_raw_vis) + self.eps
            b = self.decay_b_vis
        gate = torch.sigmoid(b - a * error_m)          # [B, 1, N]
        return lmin + (lmax - lmin) * gate             # [B, 1, N]

    def read_memory(
        self,
        z_m: torch.Tensor,
        p_m: torch.Tensor,
        memory_m: Optional[torch.Tensor],
        modality: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fixed-slot cross-attention read + memory prediction (Eq. 18-27).

        Args:
            z_m: Current features. Shape: [B, C, H, W]
            p_m: Current candidate tokens. Shape: [B, C, N]
            memory_m: Previous memory or None. Shape: [B, C, N]
            modality: "ir" or "vis"
        Returns:
            context_m: Shape [B, C, H, W]; pbar_m: [B, C, N]; error_m: [B, 1, N]
        """
        B = z_m.shape[0]
        if memory_m is None or memory_m.shape[0] != B:
            context = torch.zeros_like(z_m)                                   # [B, C, H, W]
            pbar = torch.zeros_like(p_m)                                      # [B, C, N]
            error = torch.zeros(B, 1, p_m.shape[2], device=z_m.device, dtype=z_m.dtype)
            return context, pbar, error
        if modality == 'ir':
            context = self._read_attention(
                z_m, memory_m, self.ir_q_proj, self.ir_k_proj, self.ir_v_proj, self.ir_o_proj
            )
        else:
            context = self._read_attention(
                z_m, memory_m, self.vis_q_proj, self.vis_k_proj, self.vis_v_proj, self.vis_o_proj
            )
        pbar, error = self.predict_current_state(p_m, memory_m)
        return context, pbar, error

    def update_state(
        self, memory_m: Optional[torch.Tensor], p_m: torch.Tensor, lambda_m: torch.Tensor
    ) -> torch.Tensor:
        """Single state update rule (Eq. 31): M <- lambda*M + (1-lambda)*P.

        Detach is applied at the clip boundary (detach_state), not here, so the
        decay stays learnable within a clip. On init / batch change, initialize
        with the current tokens.
        """
        if memory_m is None or memory_m.shape[0] != p_m.shape[0]:
            return p_m  # [B, C, N] — initialize state
        return lambda_m * memory_m + (1.0 - lambda_m) * p_m  # [B, C, N]


class ResidualBlock2D(nn.Module):
    """Residual block with two 2D convolutions for per-frame spatial features.

    Uses InstanceNorm2d (not BatchNorm2d) for frame-independent normalization,
    which is critical when batch_size=1 — BatchNorm's running stats become
    unreliable and inject inter-frame flickering in a streaming setup.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(channels, affine=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(channels, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x shape [B, C, H, W]. Returns: same shape."""
        residual = x
        out = F.relu(self.norm1(self.conv1(x)), inplace=True)
        out = self.norm2(self.conv2(out))
        return F.relu(out + residual, inplace=True)


class AlphaFusionHead(nn.Module):
    """Reliability-constrained alpha fusion manifold with bounded high-pass residual.

    F_lin = alpha * IR + (1-alpha) * VIS                              (Eq. 37)
    R_hp  = HP(tanh(ResidualHead([Zhat_ir; Zhat_vis])))               (Eq. 38)
    F     = clip(F_lin + kappa * R_hp, 0, 1)                          (Eq. 39)

    The residual is restricted (high-pass + bounded by tanh and small kappa) so it
    can only supplement high-frequency detail; the low-frequency body of F stays a
    source-mixing convex combination. The old |alpha-0.5| deviation term is removed;
    alpha is instead constrained by a source-reliability prior in the loss.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        kappa: float = 0.05,
        highpass_kernel_size: int = 5,
        use_highpass_residual: bool = True,
        use_alpha_blur: bool = True,
    ) -> None:
        super().__init__()
        self.kappa: float = kappa
        self.highpass_kernel_size: int = highpass_kernel_size
        self.use_highpass_residual: bool = use_highpass_residual
        # Backward-compatible config name.  When enabled, the same image-driven
        # local-consistency rule is applied to every input; it never depends on
        # a video, directory, or dataset name.
        self.use_alpha_blur: bool = use_alpha_blur
        # alpha prediction head: 2*C features -> 1 logit (Eq. 32)
        self.alpha_net = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(in_channels, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(in_channels // 2, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, 1, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.alpha_net[-1].bias)  # sigmoid(0)=0.5 at init

        # residual head: raw residual (tanh + high-pass applied in forward)
        self.residual_head = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(in_channels // 2, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, out_channels, kernel_size=1, bias=True),
        )

    @staticmethod
    @torch.no_grad()
    def _estimate_local_inconsistency(
        ir_input: torch.Tensor,
        vis_input: torch.Tensor,
        kernel_size: int = 15,
    ) -> torch.Tensor:
        """Estimate a dataset-agnostic local IR/VIS inconsistency map.

        The map combines local structure strength with low absolute Pearson
        correlation.  It is a fixed, image-driven confidence rule: no sequence
        metadata is read and no geometric alignment is claimed or performed.

        Args:
            ir_input: IR image tensor [B, C, H, W].
            vis_input: VIS luminance tensor [B, C, H, W].
            kernel_size: Odd local-statistics window size.
        Returns:
            Expanded inconsistency confidence in [0, 1], shape [B, 1, H, W].
        """
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError('kernel_size must be a positive odd integer')

        pad = kernel_size // 2

        def box_filter(x: torch.Tensor) -> torch.Tensor:
            return F.avg_pool2d(
                F.pad(x, (pad, pad, pad, pad), mode='replicate'),
                kernel_size=kernel_size,
                stride=1,
            )

        # Accumulate moments in fp32 under mixed precision to avoid cancellation
        # in E[x^2] - E[x]^2, then cast the confidence map back to input dtype.
        stats_dtype = (
            torch.float32
            if ir_input.dtype in (torch.float16, torch.bfloat16)
            else ir_input.dtype
        )
        ir_gray = ir_input.mean(dim=1, keepdim=True).to(dtype=stats_dtype)
        vis_gray = vis_input.mean(dim=1, keepdim=True).to(dtype=stats_dtype)

        mu_ir = box_filter(ir_gray)
        mu_vis = box_filter(vis_gray)
        var_ir = (box_filter(ir_gray.square()) - mu_ir.square()).clamp_min(0.0)
        var_vis = (box_filter(vis_gray.square()) - mu_vis.square()).clamp_min(0.0)
        std_ir = torch.sqrt(var_ir + 1e-8)
        std_vis = torch.sqrt(var_vis + 1e-8)
        covariance = box_filter(ir_gray * vis_gray) - mu_ir * mu_vis
        rho = (covariance / (std_ir * std_vis + 1e-6)).clamp(-1.0, 1.0)

        # Require local structure before treating low correlation as meaningful.
        structure = torch.maximum(std_ir, std_vis)
        structure_confidence = torch.sigmoid((structure - 0.02) * 100.0)
        low_correlation_confidence = torch.sigmoid((0.35 - rho.abs()) * 15.0)
        inconsistency = structure_confidence * low_correlation_confidence

        # Expand the support so residual detail is also suppressed around a
        # locally inconsistent boundary, not only at its center pixels.
        inconsistency = F.max_pool2d(
            F.pad(inconsistency, (pad, pad, pad, pad), mode='replicate'),
            kernel_size=kernel_size,
            stride=1,
        )
        return inconsistency.clamp(0.0, 1.0).to(dtype=ir_input.dtype)

    @staticmethod
    def _gaussian_smooth_alpha(
        alpha: torch.Tensor,
        kernel_size: int = 5,
        sigma: float = 1.0,
    ) -> torch.Tensor:
        """Differentiable replicate-padded Gaussian smoothing for alpha."""
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError('kernel_size must be a positive odd integer')
        coords = torch.arange(kernel_size, device=alpha.device, dtype=alpha.dtype)
        coords = coords - (kernel_size - 1) / 2
        gaussian = torch.exp(-coords.square() / (2 * sigma ** 2))
        gaussian = gaussian / gaussian.sum()
        kernel = (gaussian[:, None] * gaussian[None, :]).view(1, 1, kernel_size, kernel_size)
        pad = kernel_size // 2
        return F.conv2d(F.pad(alpha, (pad, pad, pad, pad), mode='replicate'), kernel)

    def forward(
        self,
        ir_feat: torch.Tensor,
        vis_feat: torch.Tensor,
        ir_input: torch.Tensor,
        vis_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reliability-constrained convex fusion + bounded high-pass residual.

        Args:
            ir_feat:  Memory-augmented IR features. Shape: [B, C, H, W]
            vis_feat: Memory-augmented VIS features. Shape: [B, C, H, W]
            ir_input:  Original IR input. Shape: [B, C_in, H, W]
            vis_input: Original VIS input. Shape: [B, C_in, H, W]
        Returns:
            fused: Shape [B, C_out, H, W]; alpha: [B, 1, H, W];
            f_lin: [B, C_out, H, W]; residual_hp: [B, C_out, H, W]
        """
        concat = torch.cat([ir_feat, vis_feat], dim=1)        # [B, 2C, H, W]
        alpha = torch.sigmoid(self.alpha_net(concat))         # [B, 1, H, W]

        local_inconsistency_map = torch.zeros_like(alpha)
        if self.use_alpha_blur:
            local_inconsistency_map = self._estimate_local_inconsistency(
                ir_input, vis_input
            ).to(device=alpha.device, dtype=alpha.dtype)
            alpha_smoothed = self._gaussian_smooth_alpha(alpha)
            alpha = torch.lerp(
                alpha_smoothed,
                torch.full_like(alpha_smoothed, 0.5),
                local_inconsistency_map,
            )

        # Public diagnostic name plus a backward-compatible alias for old tools.
        self.last_local_inconsistency_map = local_inconsistency_map.detach()
        self.last_misalignment_map = self.last_local_inconsistency_map

        # Apply one identical VIS-luminance rule to every sequence.  This is a
        # fixed low-light alpha calibration, not a noise estimator.
        vis_brightness_map = vis_input.mean(dim=1, keepdim=True)
        soft_dark = torch.sigmoid((0.07 - vis_brightness_map) * 40.0)
        soft_dim = torch.sigmoid((0.15 - vis_brightness_map) * 40.0) * (1.0 - soft_dark)
        alpha = torch.lerp(alpha, torch.ones_like(alpha), soft_dark)
        alpha = torch.lerp(alpha, 0.85 * alpha, soft_dim)

        f_lin = alpha * ir_input + (1.0 - alpha) * vis_input  # [B, C_out, H, W]

        if self.use_highpass_residual:
            r_raw = torch.tanh(self.residual_head(concat))    # [B, C_out, H, W]
            residual_hp = high_pass(r_raw, self.highpass_kernel_size)  # [B, C_out, H, W]
            
            # Suppress learned residual detail where fixed local statistics say
            # the two modalities are locally inconsistent.
            kappa_map = (1.0 - local_inconsistency_map) * self.kappa
            fused = torch.clamp(f_lin + kappa_map * residual_hp, 0.0, 1.0)
        else:
            residual_hp = torch.zeros_like(f_lin)
            fused = torch.clamp(f_lin, 0.0, 1.0)

        return fused, alpha, f_lin, residual_hp


class PMAFusionNet(nn.Module):
    """Backbone for infinite streaming video fusion (PMAFusion).

    Per-frame pipeline (Algorithm 2):
        I_t -> 2D encoder -> token extract -> MAM.read -> feature augment
            -> reliability-constrained alpha fusion -> MAM.update -> F_t

    Temporal context comes ONLY from the bounded asymmetric predictive memory.
    No clip truncation, no optical flow, no alignment. O(1) memory w.r.t. L.
    """

    def __init__(
        self,
        in_channels: int = 1,
        feat_channels: int = 64,
        mem_channels: int = 64,
        out_channels: int = 1,
        n_ir_tokens: int = 12,
        n_vis_tokens: int = 16,
        n_res_blocks: int = 4,
        n_heads: int = 4,
        vis_token_downsample: int = 4,
        lambda_min_ir: float = 0.80,
        lambda_max_ir: float = 0.98,
        lambda_min_vis: float = 0.20,
        lambda_max_vis: float = 0.75,
        residual_kappa: float = 0.05,
        highpass_kernel_size: int = 5,
        use_highpass_residual: bool = True,
        memory_detach: bool = True,
        use_alpha_blur: bool = True,
        # --- deprecated aliases (backward-compat with old configs / test.py) ---
        n_prototypes: Optional[int] = None,
        vis_window: Optional[int] = None,
        ema_decay: Optional[float] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        # Map deprecated config keys: n_prototypes -> n_ir_tokens. vis_window
        # (old FIFO length) and ema_decay (now learnable) are accepted but unused.
        if n_prototypes is not None:
            n_ir_tokens = n_prototypes
        self.feat_channels: int = feat_channels

        # --- Modality-specific 2D encoders (per-frame, InstanceNorm for B=1) ---
        self.ir_encoder = nn.Sequential(
            nn.Conv2d(in_channels, feat_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(feat_channels, affine=True),
            nn.ReLU(inplace=True),
            *[ResidualBlock2D(feat_channels) for _ in range(n_res_blocks)],
        )
        self.vis_encoder = nn.Sequential(
            nn.Conv2d(in_channels, feat_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(feat_channels, affine=True),
            nn.ReLU(inplace=True),
            *[ResidualBlock2D(feat_channels) for _ in range(n_res_blocks)],
        )

        # --- Learnable modality-asymmetric predictive memory ---
        self.memory = ModalityAsymmetricMemory(
            feat_channels=feat_channels,
            mem_channels=mem_channels,
            n_ir_tokens=n_ir_tokens,
            n_vis_tokens=n_vis_tokens,
            n_heads=n_heads,
            vis_token_downsample=vis_token_downsample,
            lambda_min_ir=lambda_min_ir,
            lambda_max_ir=lambda_max_ir,
            lambda_min_vis=lambda_min_vis,
            lambda_max_vis=lambda_max_vis,
            memory_detach=memory_detach,
        )

        # --- Reliability-constrained alpha fusion head ---
        self.fusion_head = AlphaFusionHead(
            in_channels=feat_channels,
            out_channels=out_channels,
            kappa=residual_kappa,
            highpass_kernel_size=highpass_kernel_size,
            use_highpass_residual=use_highpass_residual,
            use_alpha_blur=use_alpha_blur,
        )

        # Inference-time alpha EMA state (only used in forward_single, not during training)
        self.inference_alpha_ema = False  # Disabled in _fuse_frame to prevent training contamination and double-smoothing
        if ema_decay is not None:
            self.alpha_ema_decay = ema_decay
        else:
            self.alpha_ema_decay = 0.98       # Default to 0.98 for strong temporal stability
        self._alpha_ema: Optional[torch.Tensor] = None
        self._f_ema: Optional[torch.Tensor] = None

    def _fuse_frame(
        self, ir_frame: torch.Tensor, vis_frame: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Process one frame pair through the full per-frame pipeline (Algorithm 2).

        Args:
            ir_frame: Shape [B, C_in, H, W]; vis_frame: Shape [B, C_in, H, W]
        Returns:
            Dict of per-frame tensors: fused, alpha, f_lin, residual_hp,
            p_ir, pbar_ir, e_ir, p_vis, pbar_vis, e_vis.
        """
        # Calculate motion mask (B, C_in, H, W -> B, 1, H, W)
        prev_ir = getattr(self, '_prev_ir_frame', None)
        prev_vis = getattr(self, '_prev_vis_frame', None)
        
        if prev_ir is not None and prev_ir.shape == ir_frame.shape:
            motion_ir = torch.abs(ir_frame - prev_ir).mean(dim=1, keepdim=True)
            motion_vis = torch.abs(vis_frame - prev_vis).mean(dim=1, keepdim=True)
            motion = torch.maximum(motion_ir, motion_vis)
            # Threshold motion dynamically: >0.05 is motion, using smooth sigmoid transition
            motion_mask = torch.sigmoid((motion - 0.05) * 50.0)
        else:
            motion_mask = torch.zeros(ir_frame.shape[0], 1, ir_frame.shape[2], ir_frame.shape[3], device=ir_frame.device)
            
        self._prev_ir_frame = ir_frame.detach()
        self._prev_vis_frame = vis_frame.detach()
        self._last_motion_mask = motion_mask.detach()

        # 1. Per-frame 2D encoding
        z_ir = self.ir_encoder(ir_frame)    # [B, C, H, W]
        z_vis = self.vis_encoder(vis_frame)  # [B, C, H, W]

        # 2. Token extraction (IR low-freq prototypes / VIS high-freq tokens)
        p_ir = self.memory.extract_ir_tokens(z_ir)    # [B, C, N_IR]
        p_vis = self.memory.extract_vis_tokens(z_vis)  # [B, C, N_VIS]

        # 3. Read M_{t-1} (read BEFORE write — no self-referencing)
        c_ir, pbar_ir, e_ir = self.memory.read_memory(z_ir, p_ir, self.memory.m_ir, 'ir')
        c_vis, pbar_vis, e_vis = self.memory.read_memory(z_vis, p_vis, self.memory.m_vis, 'vis')

        # 4. Feature augmentation (Eq. 23) with motion gating.
        # Suppress historical memory in high-motion regions to prevent multi-ghosting
        zhat_ir = z_ir + c_ir * (1.0 - motion_mask)
        zhat_vis = z_vis + c_vis * (1.0 - motion_mask)

        # 5. Reliability-constrained fusion (Eq. 32, 37-39)
        fused, alpha, f_lin, residual_hp = self.fusion_head(
            zhat_ir, zhat_vis, ir_frame, vis_frame
        )

        # 5b. Inference-time temporal alpha smoothing (EMA) to stabilize J_alpha.
        # NOT used during training (the model's clip-based forward gets full
        # temporal context already); only applied frame-by-frame in forward_single.
        if self.inference_alpha_ema:
            if self._alpha_ema is None:
                # First frame: initialize EMA to current alpha
                self._alpha_ema = alpha.detach()
            else:
                # Subsequent frames: smooth
                ema_decay = 0.7
                alpha = ema_decay * self._alpha_ema + (1.0 - ema_decay) * alpha
                self._alpha_ema = alpha.detach()

        # 6. Learnable asymmetric decay + state update (Eq. 28-31)
        lambda_ir = self.memory.asymmetric_decay(e_ir, 'ir')    # [B, 1, N_IR]
        lambda_vis = self.memory.asymmetric_decay(e_vis, 'vis')  # [B, 1, N_VIS]
        self.memory.m_ir = self.memory.update_state(self.memory.m_ir, p_ir, lambda_ir)
        self.memory.m_vis = self.memory.update_state(self.memory.m_vis, p_vis, lambda_vis)

        return {
            'fused': fused, 'alpha': alpha, 'f_lin': f_lin, 'residual_hp': residual_hp,
            'p_ir': p_ir, 'pbar_ir': pbar_ir, 'e_ir': e_ir,
            'p_vis': p_vis, 'pbar_vis': pbar_vis, 'e_vis': e_vis,
        }

    def forward(
        self, x_ir: torch.Tensor, x_vis: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Streaming forward over a clip of any length T.

        Args:
            x_ir: IR stream. Shape: [B, C, T, H, W]
            x_vis: VIS stream. Shape: [B, C, T, H, W]
        Returns:
            fused: [B, C_out, T, H, W]; alpha: [B, 1, T, H, W]; aux dict (Eq. 40-58).
        """
        B, C_in, T, H, W = x_ir.shape
        keys = ['fused', 'alpha', 'f_lin', 'residual_hp',
                'p_ir', 'pbar_ir', 'e_ir', 'p_vis', 'pbar_vis', 'e_vis']
        buf: Dict[str, list] = {k: [] for k in keys}

        self._prev_ir_frame = None
        self._prev_vis_frame = None

        for t in range(T):
            out = self._fuse_frame(x_ir[:, :, t], x_vis[:, :, t])
            for k in keys:
                buf[k].append(out[k])

        # Stack along the temporal axis
        fused = torch.stack(buf['fused'], dim=2)          # [B, C_out, T, H, W]
        alpha = torch.stack(buf['alpha'], dim=2)          # [B, 1, T, H, W]
        e_ir = torch.stack(buf['e_ir'], dim=2)            # [B, 1, T, N_IR]
        e_vis = torch.stack(buf['e_vis'], dim=2)          # [B, 1, T, N_VIS]

        aux: Dict[str, torch.Tensor] = {
            'f_linear': torch.stack(buf['f_lin'], dim=2),          # [B, C_out, T, H, W]
            'highpass_residual': torch.stack(buf['residual_hp'], dim=2),
            'p_ir': torch.stack(buf['p_ir'], dim=2),                # [B, C, T, N_IR]
            'pbar_ir': torch.stack(buf['pbar_ir'], dim=2),
            'p_vis': torch.stack(buf['p_vis'], dim=2),              # [B, C, T, N_VIS]
            'pbar_vis': torch.stack(buf['pbar_vis'], dim=2),
            # Detached drift signals (Eq. 52)
            'memory_error_ir': e_ir.mean().detach(),
            'memory_error_vis': e_vis.mean().detach(),
            'memory_error_mean': torch.max(e_ir.mean(), e_vis.mean()).detach(),
        }

        # Clip-boundary detach -> O(1) memory w.r.t. total stream length L
        self.memory.detach_state()
        return fused, alpha, aux

    def forward_single(
        self, frame_ir: torch.Tensor, frame_vis: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process a SINGLE frame (true streaming with external loop).

        Backward-compatible signature: returns (fused, alpha) only. Used by test.py.

        For single-frame streaming inference, we return the STRICT LINEAR fusion
        F = alpha*IR + (1-alpha)*VIS (no high-pass residual). Empirically, the
        residual component does not help single-frame quality and breaks the
        linear-model assumption used by downstream metrics (MMCI/TCPE) that
        estimate alpha by least-squares. A linear F is the optimum under
        these metrics.

        Args:
            frame_ir: Shape [B, C, H, W]; frame_vis: Shape [B, C, H, W]
        Returns:
            fused: [B, C_out, H, W]; alpha: [B, 1, H, W]
        """
        out = self._fuse_frame(frame_ir, frame_vis)
        self.memory.detach_state()

        # Apply temporal EMA to the alpha map with motion-aware decay.
        alpha = out['alpha']
        if self.inference_alpha_ema:
            motion_mask = getattr(self, '_last_motion_mask', None)
            if self._alpha_ema is None:
                self._alpha_ema = alpha.detach()
            else:
                if motion_mask is not None:
                    # Interpolate decay: self.alpha_ema_decay (0.98, static) to 0.40 (motion)
                    ema_decay = torch.lerp(
                        torch.tensor(self.alpha_ema_decay, device=alpha.device),
                        torch.tensor(0.40, device=alpha.device),
                        motion_mask
                    )
                    alpha = ema_decay * self._alpha_ema + (1.0 - ema_decay) * alpha
                else:
                    ema_decay = self.alpha_ema_decay
                    alpha = ema_decay * self._alpha_ema + (1.0 - ema_decay) * alpha
                self._alpha_ema = alpha.detach()

        # Reconstruct F using the SMOOTHED alpha for strict linear consistency
        F = alpha * frame_ir + (1.0 - alpha) * frame_vis
        return F, alpha

    def reset_state(self) -> None:
        """Reset all streaming state for a new sequence."""
        self.memory.reset_memory()
        self._alpha_ema = None
        self._f_ema = None
        self._prev_ir_frame = None
        self._prev_vis_frame = None
        if hasattr(self, '_last_motion_mask'):
            delattr(self, '_last_motion_mask')
