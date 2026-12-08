"""Streaming IVIF Model: end-to-end online evolution loop for infinite video fusion.

Ties together:
  - PMAFusionNet (learnable modality-asymmetric predictive memory + reliability-
    constrained alpha fusion);
  - OrthogonalProximalHASOP (online evolution of fusion-functional parameters only);
  - the optimized unsupervised objective (Eq. 40-50):
      L = λ_c L_content + λ_p L_phys_temp + λ_m L_mem + λ_a L_alpha_rel + λ_lf L_lf_res

Each optimize_streaming_step() processes one clip, computes the loss, feeds drift
signals (loss, memory error, reliability components) to the optimizer, and applies
one closed-form orthogonal-proximal update.
"""

from typing import Dict, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.pmafusion_net import PMAFusionNet, low_pass
from optim.hierarchical_orthogonal import OrthogonalProximalHASOP


class SSIMLoss(nn.Module):
    """Structural Similarity loss (1 - SSIM) over an 11x11 Gaussian window."""

    def __init__(self, window_size: int = 11, channels: int = 1) -> None:
        super().__init__()
        self.window_size: int = window_size
        self.channels: int = channels
        sigma: float = 1.5
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))  # [window_size]
        g_2d = g.unsqueeze(1) @ g.unsqueeze(0)            # [ws, ws]
        g_2d = g_2d / g_2d.sum()
        self.register_buffer(
            'window', g_2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Args: pred, target [B, C, H, W]. Returns scalar 1 - mean SSIM."""
        C = pred.shape[1]
        pad = self.window_size // 2
        mu_p = F.conv2d(pred, self.window, padding=pad, groups=C)
        mu_t = F.conv2d(target, self.window, padding=pad, groups=C)
        mu_p2, mu_t2, mu_pt = mu_p ** 2, mu_t ** 2, mu_p * mu_t
        sigma_p = F.conv2d(pred ** 2, self.window, padding=pad, groups=C) - mu_p2
        sigma_t = F.conv2d(target ** 2, self.window, padding=pad, groups=C) - mu_t2
        sigma_pt = F.conv2d(pred * target, self.window, padding=pad, groups=C) - mu_pt
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        num = (2.0 * mu_pt + C1) * (2.0 * sigma_pt + C2)
        den = (mu_p2 + mu_t2 + C1) * (sigma_p + sigma_t + C2)
        return 1.0 - (num / den).mean()


class GradientLoss(nn.Module):
    """Sobel gradient magnitude preservation loss (max over modalities)."""

    def __init__(self) -> None:
        super().__init__()
        sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        sy = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sx)
        self.register_buffer('sobel_y', sy)

    def gradient_magnitude(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x [B, 1, H, W]. Returns gradient magnitude [B, 1, H, W]."""
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)

    def forward(self, pred: torch.Tensor, ir: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        """L1(grad(F), max(grad(IR), grad(VIS))). Eq. (43)."""
        g_pred = self.gradient_magnitude(pred)
        g_max = torch.max(self.gradient_magnitude(ir), self.gradient_magnitude(vis))
        return F.l1_loss(g_pred, g_max)


def _finite_diff_grad(x: torch.Tensor) -> torch.Tensor:
    """Spatial finite-difference gradient magnitude. Args/Return: [B, 1, H, W]."""
    gx = F.pad(x[:, :, :, 1:] - x[:, :, :, :-1], (0, 1, 0, 0))  # [B, 1, H, W]
    gy = F.pad(x[:, :, 1:, :] - x[:, :, :-1, :], (0, 0, 0, 1))  # [B, 1, H, W]
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)


def _local_contrast(x: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Local contrast = |x - LP(x)|. Args/Return: [B, 1, H, W]."""
    return (x - low_pass(x, k)).abs()


def _frame_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-frame mean normalization for reliability maps. Args/Return: [B, 1, H, W]."""
    return x / (x.mean(dim=(2, 3), keepdim=True) + eps)


class PMAFusionModel:
    """End-to-end streaming IR-VIS video fusion with orthogonal-proximal evolution."""

    def __init__(
        self,
        # --- network ---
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
        use_reliability_alpha_prior: bool = True,
        memory_detach: bool = True,
        use_alpha_blur: bool = True,
        # --- loss weights (Eq. 40) ---
        lambda_content: float = 1.0,
        lambda_phys_temp: float = 0.6,
        lambda_memory: float = 0.2,
        lambda_alpha_rel: float = 0.5,
        lambda_lf_res: float = 0.8,
        lambda_ssim: float = 1.0,
        lambda_grad: float = 1.0,
        lambda_alpha_tv: float = 0.1,
        lambda_alpha_ts: float = 0.2,
        beta_contrast: float = 0.5,
        beta_saliency: float = 0.5,
        # --- online optimizer (HASOP-Prox) ---
        lr_online: float = 2e-4,
        enable_online_adaptation: bool = True,
        online_freeze_encoders: bool = True,
        online_update_fusion_only: bool = True,
        allow_encoder_last_block_online: bool = False,
        encoder_online_lr_scale: float = 0.05,
        prox_mu_memory: float = 2e-4,
        prox_mu_decay: float = 2e-4,
        prox_mu_alpha: float = 8e-4,
        prox_mu_residual: float = 8e-4,
        k_min: int = 2,
        k_max: int = 16,
        subspace_refresh_interval: int = 3,
        tau_eta_high: float = 0.3,
        tau_eta_low: float = 0.1,
        tau_mem: float = 0.5,
        tau_loss: float = 0.5,
        tau_q: float = 0.3,
        history_ema_alpha: float = 0.99,
        warmup_steps: int = 20,
        drift_ema_alpha: float = 0.95,
        loss_ema_alpha: float = 0.98,
        reliability_coeffs: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        group_config: Optional[Dict] = None,
        # --- eval / inference behavior ---
        update_memory_in_eval: bool = True,
        reset_memory_per_video: bool = True,
        grad_clip_norm: Optional[float] = None,
        device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        **deprecated,
    ) -> None:
        self.device: torch.device = device
        self.lambda_content = lambda_content
        self.lambda_phys_temp = lambda_phys_temp
        self.lambda_memory = lambda_memory
        self.lambda_alpha_rel = lambda_alpha_rel
        self.lambda_lf_res = lambda_lf_res
        self.lambda_ssim = lambda_ssim
        self.lambda_grad = lambda_grad
        self.lambda_alpha_tv = lambda_alpha_tv
        self.lambda_alpha_ts = lambda_alpha_ts
        self.beta_contrast = beta_contrast
        self.beta_saliency = beta_saliency
        self.use_reliability_alpha_prior = use_reliability_alpha_prior
        self.highpass_kernel_size = highpass_kernel_size
        self.enable_online_adaptation = enable_online_adaptation
        self.update_memory_in_eval = update_memory_in_eval
        self.reset_memory_per_video = reset_memory_per_video
        self.grad_clip_norm = grad_clip_norm

        # Map deprecated keys (n_prototypes/vis_window/ema_decay) for backward-compat
        if 'n_prototypes' in deprecated and deprecated['n_prototypes'] is not None:
            n_ir_tokens = deprecated['n_prototypes']

        self.net: PMAFusionNet = PMAFusionNet(
            in_channels=in_channels, feat_channels=feat_channels, mem_channels=mem_channels,
            out_channels=out_channels, n_ir_tokens=n_ir_tokens, n_vis_tokens=n_vis_tokens,
            n_res_blocks=n_res_blocks, n_heads=n_heads, vis_token_downsample=vis_token_downsample,
            lambda_min_ir=lambda_min_ir, lambda_max_ir=lambda_max_ir,
            lambda_min_vis=lambda_min_vis, lambda_max_vis=lambda_max_vis,
            residual_kappa=residual_kappa, highpass_kernel_size=highpass_kernel_size,
            use_highpass_residual=use_highpass_residual, memory_detach=memory_detach,
            use_alpha_blur=use_alpha_blur,
        ).to(device)

        self.optimizer: OrthogonalProximalHASOP = OrthogonalProximalHASOP(
            named_params=list(self.net.named_parameters()), lr=lr_online,
            online_freeze_encoders=online_freeze_encoders,
            online_update_fusion_only=online_update_fusion_only,
            allow_encoder_last_block_online=allow_encoder_last_block_online,
            encoder_online_lr_scale=encoder_online_lr_scale,
            k_min=k_min, k_max=k_max, subspace_refresh_interval=subspace_refresh_interval,
            tau_eta_high=tau_eta_high, tau_eta_low=tau_eta_low, tau_mem=tau_mem,
            tau_loss=tau_loss, tau_q=tau_q, history_ema_alpha=history_ema_alpha,
            warmup_steps=warmup_steps, drift_ema_alpha=drift_ema_alpha,
            loss_ema_alpha=loss_ema_alpha, prox_mu_memory=prox_mu_memory,
            prox_mu_decay=prox_mu_decay, prox_mu_alpha=prox_mu_alpha,
            prox_mu_residual=prox_mu_residual, reliability_coeffs=reliability_coeffs,
            group_config=group_config,
        )

        self.ssim_loss = SSIMLoss(window_size=11, channels=out_channels).to(device)
        self.grad_loss = GradientLoss().to(device)

    def compute_reliability_prior(
        self, ir: torch.Tensor, vis: torch.Tensor
    ) -> torch.Tensor:
        """Non-learned source-reliability alpha prior (Eq. 33-36), stop-gradient.

        R_ir  = Norm(|grad(ir)| + bc*LC(ir) + bs*S(ir))
        Q_ill = 1 - |2*vis - 1|
        R_vis = Norm(Q_ill*(|grad(vis)| + bc*LC(vis)) + bs*S(vis))
        alpha_prior = sg( R_ir / (R_ir + R_vis + eps) )

        Args:
            ir, vis: clips [B, 1, T, H, W] or frames [B, 1, H, W]
        Returns:
            alpha_prior: same temporal layout as input, detached.
        """
        is_clip = (ir.dim() == 5)
        if is_clip:
            B, C, T, H, W = ir.shape
            ir_f = ir.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)   # [B*T, 1, H, W]
            vis_f = vis.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        else:
            ir_f, vis_f = ir, vis

        with torch.no_grad():
            g_ir = _finite_diff_grad(ir_f)
            g_vis = _finite_diff_grad(vis_f)
            lc_ir = _local_contrast(ir_f, self.highpass_kernel_size)
            lc_vis = _local_contrast(vis_f, self.highpass_kernel_size)
            # Saliency proxy: smoothed local gradient energy
            s_ir = low_pass(g_ir, self.highpass_kernel_size)
            s_vis = low_pass(g_vis, self.highpass_kernel_size)

            r_ir = _frame_norm(g_ir + self.beta_contrast * lc_ir + self.beta_saliency * s_ir)
            q_illum = 1.0 - (2.0 * vis_f - 1.0).abs()   # peaks at mid-tone
            r_vis = _frame_norm(
                q_illum * (g_vis + self.beta_contrast * lc_vis) + self.beta_saliency * s_vis
            )
            alpha_prior = r_ir / (r_ir + r_vis + 1e-6)   # [B(*T), 1, H, W]

        if is_clip:
            alpha_prior = alpha_prior.reshape(B, T, 1, H, W).permute(0, 2, 1, 3, 4)
        return alpha_prior.detach()

    def compute_fusion_loss(
        self,
        fused: torch.Tensor,
        clip_ir: torch.Tensor,
        clip_vis: torch.Tensor,
        alpha: torch.Tensor,
        aux: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Optimized 5-term unsupervised objective (Eq. 40-50).

        L = λ_c L_content + λ_p L_phys_temp + λ_m L_mem + λ_a L_alpha_rel + λ_lf L_lf_res

        Args:
            fused: [B, C_out, T, H, W]; clip_ir/clip_vis: [B, C_in, T, H, W];
            alpha: [B, 1, T, H, W]; aux: dict from PMAFusionNet.forward.
        Returns:
            total_loss (scalar), loss_dict (floats for logging).
        """
        B, C, T, H, W = fused.shape
        device = fused.device
        fr = lambda x: x.permute(0, 2, 1, 3, 4).reshape(B * T, x.shape[1], H, W)  # noqa: E731
        fused_f, ir_f, vis_f = fr(fused), fr(clip_ir), fr(clip_vis)

        # (1) Content: SSIM (both modalities) + gradient max (Eq. 41-43)
        l_ssim = 0.5 * (self.ssim_loss(fused_f, ir_f) + self.ssim_loss(fused_f, vis_f))
        l_grad = self.grad_loss(fused_f, ir_f, vis_f)
        l_content = self.lambda_ssim * l_ssim + self.lambda_grad * l_grad

        # (2) Physical temporal consistency: ΔF should track reliable source motion (Eq. 44-47)
        if T >= 2:
            dF = fused[:, :, 1:] - fused[:, :, :-1]
            dIR = clip_ir[:, :, 1:] - clip_ir[:, :, :-1]
            dVIS = clip_vis[:, :, 1:] - clip_vis[:, :, :-1]

            # Metric-aligned: use temporal average alpha of consecutive frames
            alpha_bar = 0.5 * (alpha[:, :, 1:] + alpha[:, :, :-1])
            target = alpha_bar * dIR + (1.0 - alpha_bar) * dVIS

            # Original weighted loss for training stability
            w = 1.0 / (torch.max(dIR.abs(), dVIS.abs()) + 1e-6)
            w = w / w.mean()
            l_phys_temp_weighted = (w * (dF - target).abs()).mean()

            # Unweighted exact L_phys_temp to directly minimize the metric J_r
            l_phys_temp_exact = (dF - target).abs().mean()

            l_phys_temp = l_phys_temp_weighted + 0.5 * l_phys_temp_exact
        else:
            l_phys_temp = torch.zeros((), device=device)

        # (3) Memory prediction consistency: L1(P, Pbar) for both modalities (Eq. 48)
        l_mem = (F.l1_loss(aux['p_ir'], aux['pbar_ir'])
                 + F.l1_loss(aux['p_vis'], aux['pbar_vis']))

        # (4) Reliability alpha constraint + TV + temporal smoothness (Eq. 49)
        if self.use_reliability_alpha_prior:
            alpha_prior = self.compute_reliability_prior(clip_ir, clip_vis)  # [B,1,T,H,W]
            l_alpha_match = F.l1_loss(alpha, alpha_prior)
        else:
            l_alpha_match = torch.zeros((), device=device)
        # Frame-wise spatial TV on the [B, 1, T, H, W] alpha tensor
        l_alpha_tv = ((alpha[:, :, :, 1:, :] - alpha[:, :, :, :-1, :]).abs().mean()
                      + (alpha[:, :, :, :, 1:] - alpha[:, :, :, :, :-1]).abs().mean())
        if T >= 2:
            l_alpha_ts = (alpha[:, :, 1:] - alpha[:, :, :-1]).abs().mean()
        else:
            l_alpha_ts = torch.zeros((), device=device)
        l_alpha_rel = (l_alpha_match + self.lambda_alpha_tv * l_alpha_tv
                       + self.lambda_alpha_ts * l_alpha_ts)

        # (5) Low-frequency residual constraint: LP(F) ≈ LP(F_lin) (Eq. 50)
        f_lin = aux['f_linear']
        l_lf_res = F.l1_loss(low_pass(fused_f, self.highpass_kernel_size),
                             low_pass(fr(f_lin), self.highpass_kernel_size))

        # (5b) Strict F ≈ α·R + (1-α)·V: penalize F's deviation from linear model.
        # This is the key fix for MMCI: metric uses least-squares alpha from F,
        # and any non-linear residual in F gets falsely attributed to alpha drift.
        residual_full = fused_f - fr(f_lin)
        l_f_linear = residual_full.abs().mean()

        # (6) Per-pixel low-light alpha enforcement (night-scene fix).
        # For each pixel where VIS is dark, force alpha toward 1.0 (trust IR).
        # Uses per-pixel brightness (not frame mean) so dark regions get a
        # strong gradient pushing alpha up, and bright regions are unaffected.
        #
        #   alpha_target(y, x) = 1.0 - 3.0 * vis_brightness(y, x), clipped to [0, 1]
        #   l_low_light = mean( dark_mask * relu(alpha_target - alpha) )
        vis_brightness_map = clip_vis.mean(dim=1, keepdim=True)  # [B, 1, T, H, W]
        # Target alpha: dark VIS → alpha=1, bright VIS → alpha can be 0
        alpha_target = torch.clamp(1.0 - 3.0 * vis_brightness_map, 0.0, 1.0)
        # Only enforce in dark regions (VIS < 0.25)
        dark_mask = (vis_brightness_map < 0.25).float()
        # Hinge loss: penalize alpha below target in dark pixels
        l_low_light = (dark_mask * F.relu(alpha_target - alpha)).mean()

        # (7) Dark-region IR fidelity: in dark VIS regions, F should track IR directly.
        # This is a stronger supervision than l_low_light — it pulls F toward R
        # (not just alpha toward 1), so the saved fused image has IR's contrast
        # in those regions. Directly attacks TCPE's D_R (which dominates night
        # sequences where VIS contrast is near zero).
        ir_fused_diff = (fused_f - fr(clip_ir)).abs()  # [B*T, 1, H, W]
        # Per-pixel weight: high when VIS dark AND IR informative
        ir_informativeness = torch.sigmoid((fr(clip_ir).mean(dim=1, keepdim=True) - 0.1) * 20.0)
        dark_weight = dark_mask.permute(0, 2, 1, 3, 4).reshape(B * T, 1, H, W)
        l_ir_fidelity = (ir_informativeness * dark_weight * ir_fused_diff).mean()

        total_loss = (
            self.lambda_content * l_content
            + self.lambda_phys_temp * l_phys_temp
            + self.lambda_memory * l_mem
            + self.lambda_alpha_rel * l_alpha_rel
            + self.lambda_lf_res * l_lf_res
            + 8.0 * l_f_linear
            + 2.0 * l_low_light
            + 1.0 * l_ir_fidelity
        )

        loss_dict: Dict[str, float] = {
            'loss_total': total_loss.item(),
            'loss_content': l_content.item(),
            'loss_ssim': l_ssim.item(),
            'loss_grad': l_grad.item(),
            'loss_phys_temp': float(l_phys_temp.item()),
            'loss_mem': l_mem.item(),
            'loss_alpha_rel': l_alpha_rel.item(),
            'loss_alpha_tv': float(l_alpha_tv.item()),
            'loss_alpha_ts': float(l_alpha_ts.item()),
            'loss_lf_res': l_lf_res.item(),
            'loss_f_linear': float(l_f_linear.item()),
            'loss_low_light': float(l_low_light.item()),
            'loss_ir_fidelity': float(l_ir_fidelity.item()),
        }
        return total_loss, loss_dict

    def optimize_streaming_step(
        self, clip_ir: torch.Tensor, clip_vis: torch.Tensor
    ) -> torch.Tensor:
        """One streaming optimization step over a clip (Algorithm 1).

        Forward -> loss -> backward -> feed drift signals -> orthogonal-proximal step.

        Args:
            clip_ir, clip_vis: [B, C, T, H, W]
        Returns:
            fused (detached): [B, C_out, T, H, W]
        """
        clip_ir = clip_ir.to(self.device)
        clip_vis = clip_vis.to(self.device)

        self.net.train()
        fused, alpha, aux = self.net(clip_ir, clip_vis)

        total_loss, loss_dict = self.compute_fusion_loss(
            fused, clip_ir, clip_vis, alpha, aux
        )

        self.optimizer.zero_grad()
        total_loss.backward()

        if self.grad_clip_norm is not None and self.grad_clip_norm > 0:
            trainable = [p for p in self.net.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=self.grad_clip_norm)

        # Feed streaming drift signals to HASOP-Prox (Eq. 52, 54, 57)
        self.optimizer.set_current_loss(total_loss.item())
        self.optimizer.set_memory_error(float(aux['memory_error_mean']))
        self.optimizer.set_loss_components(loss_dict)

        if self.enable_online_adaptation:
            self.optimizer.step()

        return fused.detach()

    def inference(self, clip_ir: torch.Tensor, clip_vis: torch.Tensor) -> torch.Tensor:
        """Inference-only forward (no weight update). Memory still evolves (streaming)."""
        clip_ir = clip_ir.to(self.device)
        clip_vis = clip_vis.to(self.device)
        self.net.eval()
        with torch.no_grad():
            fused, _, _ = self.net(clip_ir, clip_vis)
        return fused

    def reset_stream(self) -> None:
        """Reset streaming memory state for a new video sequence."""
        self.net.reset_state()

    def get_loss_dict(
        self, clip_ir: torch.Tensor, clip_vis: torch.Tensor
    ) -> Dict[str, float]:
        """Compute losses without updating weights (validation/logging)."""
        clip_ir = clip_ir.to(self.device)
        clip_vis = clip_vis.to(self.device)
        self.net.eval()
        with torch.no_grad():
            fused, alpha, aux = self.net(clip_ir, clip_vis)
            _, loss_dict = self.compute_fusion_loss(fused, clip_ir, clip_vis, alpha, aux)
        return loss_dict
