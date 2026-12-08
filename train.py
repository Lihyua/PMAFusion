"""PMAFusion training script for infinite streaming video fusion.

Orchestrates YAML config parsing, sequential data loading, streaming model
optimization with orthogonal gradient projection, and periodic checkpointing.

Usage:
    python train.py --opt options/train_pmafusion.yml [--resume path/to/state]

Key Invariants:
    - DataLoader shuffle=False, num_workers=0 (temporal causality)
    - Memory reset on video boundary (is_new_video flag)
    - Orthogonal projection prevents catastrophic forgetting across distribution shifts
    - O(1) memory via .detach() at clip boundaries
"""

import os
import sys
import time
import argparse
import logging
import random
from typing import Dict, Any, Optional

import yaml
import numpy as np
import torch
import torchvision.utils as vutils
from torch.utils.tensorboard import SummaryWriter

from data.streaming_video_dataset import StreamingVideoDataset, create_streaming_dataloader
from models.pmafusion_model import PMAFusionModel


class ModelEMA:
    """Exponential moving average of model parameters and buffers.

    Maintains a shadow copy of all `state_dict` entries and updates them in-place
    after every training step. Used to stabilise validation: spike-prone training
    weights are smoothed across a sliding window before being evaluated.

    Why state_dict (not just parameters): captures BatchNorm running mean/var,
    which also oscillate in this streaming setup.
    """

    def __init__(self, net: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay: float = decay
        # Shadow lives on the same device as the model
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in net.state_dict().items()
        }
        self.backup: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, net: torch.nn.Module) -> None:
        """Pull current weights into the EMA shadow."""
        for k, v in net.state_dict().items():
            if k not in self.shadow:
                self.shadow[k] = v.detach().clone()
                continue
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                # Int buffers (BN num_batches_tracked etc.) just track latest
                self.shadow[k] = v.detach().clone()

    def apply_shadow(self, net: torch.nn.Module) -> None:
        """Swap shadow weights INTO the model (saving originals to `backup`)."""
        self.backup = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(self.shadow)

    def restore(self, net: torch.nn.Module) -> None:
        """Put the live training weights back into the model."""
        if not self.backup:
            return
        net.load_state_dict(self.backup)
        self.backup = {}

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        # Allow partial overlap (e.g. arch changes); skip mismatches
        for k, v in sd.items():
            if k in self.shadow and self.shadow[k].shape == v.shape:
                self.shadow[k] = v.clone()


def parse_options() -> Dict[str, Any]:
    """Parse command-line arguments and load YAML configuration.

    Returns:
        opt: Merged configuration dictionary.
    """
    parser = argparse.ArgumentParser(description='PMAFusion training')
    parser.add_argument(
        '--opt', type=str, required=True, help='Path to YAML config file.'
    )
    parser.add_argument(
        '--resume', type=str, default=None, help='Path to resume training state.'
    )
    parser.add_argument(
        '--device', type=str, default=None, help='Override device (e.g., cuda:0, cpu).'
    )
    args = parser.parse_args()

    with open(args.opt, 'r') as f:
        opt = yaml.safe_load(f)

    # Override resume path if provided via CLI
    if args.resume is not None:
        opt['path']['resume_state'] = args.resume

    if args.device is not None:
        opt['device'] = args.device

    return opt


def set_random_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logger(opt: Dict[str, Any]) -> logging.Logger:
    """Configure file and console logging.

    Args:
        opt: Configuration dictionary with path.log.

    Returns:
        logger: Configured logger instance.
    """
    log_dir = opt['path']['log']
    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, f"train_{opt['name']}.log")

    logger = logging.getLogger('PMAFusion')
    logger.setLevel(logging.INFO)

    # File handler
    fh = logging.FileHandler(log_file, mode='a')
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'
    ))
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(ch)

    return logger


def setup_tensorboard(opt: Dict[str, Any]) -> Optional[SummaryWriter]:
    """Initialize TensorBoard writer if enabled.

    Args:
        opt: Configuration dictionary.

    Returns:
        writer: TensorBoard SummaryWriter or None.
    """
    if opt.get('logger', {}).get('use_tb_logger', False):
        tb_dir = os.path.join(opt['path']['log'], 'tb')
        os.makedirs(tb_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=tb_dir)
        return writer
    return None


def save_checkpoint(
    model: PMAFusionModel,
    opt: Dict[str, Any],
    current_iter: int,
    logger: logging.Logger,
    ema: Optional[ModelEMA] = None,
) -> None:
    """Save network weights and training state.

    Args:
        model: The streaming model instance.
        opt: Configuration dictionary.
        current_iter: Current iteration number.
        logger: Logger instance.
        ema: Optional ModelEMA. When provided, the EMA shadow is saved as
             `net_iter_X.pth` (so test.py loads smoothed weights), and the
             raw training weights are saved separately as `raw_iter_X.pth`
             so training can resume bit-exactly.
    """
    save_dir = opt['path']['models']
    os.makedirs(save_dir, exist_ok=True)

    # Save network weights — EMA shadow if available, else raw weights
    net_path = os.path.join(save_dir, f'net_iter_{current_iter}.pth')
    if ema is not None:
        torch.save(ema.shadow, net_path)
        # Raw weights too, so resume continues training trajectory faithfully
        raw_path = os.path.join(save_dir, f'raw_iter_{current_iter}.pth')
        torch.save(model.net.state_dict(), raw_path)
    else:
        torch.save(model.net.state_dict(), net_path)

    # Save optimizer state
    state_dir = opt['path']['training_states']
    os.makedirs(state_dir, exist_ok=True)
    state_path = os.path.join(state_dir, f'state_iter_{current_iter}.pth')
    torch.save({
        'iter': current_iter,
        'step_count': model.optimizer.step_count,
        'online_state': model.optimizer.online_state_dict(),
    }, state_path)

    logger.info(f'Saved checkpoint at iter {current_iter}: {net_path}'
                + (' [EMA]' if ema is not None else ''))


def load_checkpoint(
    model: PMAFusionModel,
    opt: Dict[str, Any],
    logger: logging.Logger,
    ema: Optional[ModelEMA] = None,
) -> int:
    """Load network weights and training state if resume path is set.

    Args:
        model: The streaming model instance.
        opt: Configuration dictionary.
        logger: Logger instance.
        ema: Optional ModelEMA — its shadow will be restored when present.

    Returns:
        start_iter: Iteration to resume from (0 if no checkpoint).
    """
    resume_state = opt['path'].get('resume_state')
    pretrain_path = opt['path'].get('pretrain_network')

    if resume_state is not None and os.path.exists(resume_state):
        logger.info(f'Resuming training state from: {resume_state}')
        state = torch.load(resume_state, map_location=model.device)
        model.optimizer.step_count = state.get('step_count', 0)

        # Restore HASOP-Prox online evolution state (subspaces, anchors, stats)
        if 'online_state' in state:
            model.optimizer.load_online_state(state['online_state'])

        # Load network weights — prefer raw_iter (live training weights)
        # over net_iter (EMA-smoothed shadow) for bit-exact resumption
        start_iter = state['iter']
        raw_path = os.path.join(opt['path']['models'], f'raw_iter_{start_iter}.pth')
        net_path = os.path.join(opt['path']['models'], f'net_iter_{start_iter}.pth')
        if os.path.exists(raw_path):
            model.net.load_state_dict(
                torch.load(raw_path, map_location=model.device)
            )
            logger.info(f'Loaded raw training weights from: {raw_path}')
        elif os.path.exists(net_path):
            model.net.load_state_dict(
                torch.load(net_path, map_location=model.device)
            )
            logger.info(f'Loaded network weights from: {net_path} '
                        f'(no raw_iter file; this is an EMA snapshot — '
                        f'EMA shadow will be re-initialised from these weights)')

        # Restore EMA shadow if EMA is enabled
        if ema is not None:
            if os.path.exists(net_path):
                # net_iter_X.pth is the EMA shadow when EMA is enabled
                ema_sd = torch.load(net_path, map_location=model.device)
                ema.load_state_dict(ema_sd)
                logger.info(f'Loaded EMA shadow from: {net_path}')
            else:
                # No prior EMA — bootstrap from current weights
                ema.shadow = {k: v.detach().clone()
                              for k, v in model.net.state_dict().items()}
                logger.info('No EMA snapshot found; bootstrapped EMA from current weights')

        return start_iter

    elif pretrain_path is not None and os.path.exists(pretrain_path):
        logger.info(f'Loading pretrained network from: {pretrain_path}')
        strict = opt['path'].get('strict_load', True)
        model.net.load_state_dict(
            torch.load(pretrain_path, map_location=model.device), strict=strict
        )
        # Re-anchor HASOP-Prox proximal term to the loaded offline solution phi0
        model.optimizer.reset_anchor()
        logger.info('Re-anchored HASOP-Prox proximal term to pretrained weights')
        return 0

    return 0


def visualize_fusion(
    model: PMAFusionModel,
    val_loader: torch.utils.data.DataLoader,
    current_iter: int,
    vis_dir: str,
    n_samples: int = 5,
    device: torch.device = None,
) -> None:
    """Save visual comparison of IR / VIS / Fused frames during validation.

    Args:
        model: The streaming model instance.
        val_loader: Validation DataLoader (sequential).
        current_iter: Current training iteration (used in filename).
        vis_dir: Directory to save visualization images.
        n_samples: Number of clips to visualize.
        device: Device to run inference on.
    """
    import os

    model.net.eval()
    model.reset_stream()

    os.makedirs(vis_dir, exist_ok=True)

    n_saved = 0

    for data in val_loader:
        if n_saved >= n_samples:
            break

        is_new_video = data['is_new_video']
        if is_new_video.any():
            model.reset_stream()

        clip_ir = data['ir'].to(device)   # [B, 1, T, H, W]
        clip_vis = data['vis'].to(device)  # [B, 1, T, H, W]

        with torch.no_grad():
            fused, _, _ = model.net(clip_ir, clip_vis)  # [B, 1, T, H, W], alpha, aux

        # Save middle frame of the clip
        mid_t = clip_ir.shape[2] // 2
        ir_frame = clip_ir[0, 0, mid_t]
        vis_frame = clip_vis[0, 0, mid_t]
        fused_frame = fused[0, 0, mid_t]

        video_name = data['video_name'][0]
        frame_idx = data['frame_indices'][0][mid_t] if isinstance(data['frame_indices'][0], (list, tuple)) else mid_t

        # Normalize to [0, 1] for saving
        def norm(x):
            x_min, x_max = x.min(), x.max()
            if x_max - x_min < 1e-6:
                return torch.zeros_like(x)
            return (x - x_min) / (x_max - x_min)

        ir_np = norm(ir_frame).cpu()
        vis_np = norm(vis_frame).cpu()
        fused_np = norm(fused_frame).cpu()

        # Save as grid image: [3, H, W] per frame (IR, VIS, Fused)
        grid = torch.cat([ir_np, vis_np, fused_np], dim=0)  # [3, H, W]

        save_path = os.path.join(
            vis_dir,
            f'iter{current_iter:07d}_{video_name}_f{frame_idx:04d}.png'
        )
        vutils.save_image(grid, save_path, nrow=1, padding=0)
        n_saved += 1

    model.net.train()


def validate(
    model: PMAFusionModel,
    val_loader: torch.utils.data.DataLoader,
    current_iter: int,
    logger: logging.Logger,
    tb_writer: Optional[SummaryWriter] = None,
    vis_dir: Optional[str] = None,
    vis_n_samples: int = 5,
) -> Dict[str, float]:
    """Run validation on the val set (streaming, sequential).

    Args:
        model: The streaming model instance.
        val_loader: Validation DataLoader (sequential).
        current_iter: Current training iteration.
        logger: Logger instance.
        tb_writer: Optional TensorBoard writer.

    Returns:
        avg_metrics: Averaged validation metrics.
    """
    model.net.eval()
    model.reset_stream()

    total_metrics: Dict[str, float] = {}
    n_clips: int = 0

    for data in val_loader:
        # Reset memory on video boundary
        is_new_video = data['is_new_video']  # Shape: [B]
        if is_new_video.any():
            model.reset_stream()

        clip_ir = data['ir']  # Shape: [B, 1, T, H, W]
        clip_vis = data['vis']  # Shape: [B, 1, T, H, W]

        loss_dict = model.get_loss_dict(clip_ir, clip_vis)

        for k, v in loss_dict.items():
            total_metrics[k] = total_metrics.get(k, 0.0) + v
        n_clips += 1

    # Average
    avg_metrics = {k: v / max(n_clips, 1) for k, v in total_metrics.items()}

    logger.info(
        f'[Validation] iter: {current_iter} | '
        + ' | '.join(f'{k}: {v:.4f}' for k, v in avg_metrics.items())
    )

    if tb_writer is not None:
        for k, v in avg_metrics.items():
            tb_writer.add_scalar(f'val/{k}', v, current_iter)

    # Visualization
    if vis_dir is not None and vis_n_samples > 0:
        visualize_fusion(
            model, val_loader, current_iter, vis_dir,
            n_samples=vis_n_samples, device=model.device
        )
        logger.info(f'Saved {vis_n_samples} visualization samples to {vis_dir}')

    return avg_metrics


def train_streaming(opt: Dict[str, Any]) -> None:
    """Main streaming training loop.

    Implements the infinite streaming paradigm:
      - Sequential data loading (no shuffle, no temporal mixing)
      - Memory reset on video boundaries
      - Orthogonal gradient projection for continual adaptation
      - Periodic validation, logging, and checkpointing

    Args:
        opt: Full configuration dictionary from YAML.
    """
    # --- Setup ---
    set_random_seed(opt.get('manual_seed', 42))
    logger = setup_logger(opt)
    tb_writer = setup_tensorboard(opt)

    logger.info(f'Training: {opt["name"]}')
    logger.info(f'Streaming mode: {opt.get("is_streaming", False)}')

    # --- Device ---
    if 'device' in opt:
        device = torch.device(opt['device'])
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    logger.info(f'Device: {device}')

    # --- Create Datasets and DataLoaders ---
    train_dataset_opt = opt['datasets']['train']
    val_dataset_opt = opt['datasets']['val']
    train_loader_opt = opt['dataloader']['train']
    val_loader_opt = opt['dataloader']['val']

    train_loader = create_streaming_dataloader(train_dataset_opt, train_loader_opt)
    val_loader = create_streaming_dataloader(val_dataset_opt, val_loader_opt)

    logger.info(
        f'Train dataset: {len(train_loader.dataset)} clips, '
        f'batch_size={train_loader_opt["batch_size"]}, '
        f'clip_len={train_dataset_opt["clip_len"]}'
    )
    logger.info(f'Val dataset: {len(val_loader.dataset)} clips')

    # --- Initialize Model ---
    net_opt = opt['network']
    train_opt = opt['train']
    optim_opt = train_opt['optim']
    loss_opt = train_opt.get('loss', {})

    def _net(key_new, key_old, default):
        """Read a network key, accepting both new and deprecated names."""
        if key_new in net_opt:
            return net_opt[key_new]
        if key_old is not None and key_old in net_opt:
            return net_opt[key_old]
        return default

    model = PMAFusionModel(
        # --- network ---
        in_channels=net_opt['in_channels'],
        feat_channels=net_opt['feat_channels'],
        mem_channels=net_opt['mem_channels'],
        out_channels=net_opt['out_channels'],
        n_ir_tokens=_net('n_ir_tokens', 'n_prototypes', 12),
        n_vis_tokens=_net('n_vis_tokens', 'vis_window', 16),
        n_res_blocks=net_opt['n_res_blocks'],
        n_heads=net_opt['n_heads'],
        vis_token_downsample=net_opt.get('vis_token_downsample', 4),
        lambda_min_ir=net_opt.get('lambda_min_ir', 0.80),
        lambda_max_ir=net_opt.get('lambda_max_ir', 0.98),
        lambda_min_vis=net_opt.get('lambda_min_vis', 0.20),
        lambda_max_vis=net_opt.get('lambda_max_vis', 0.75),
        residual_kappa=net_opt.get('residual_kappa', 0.05),
        highpass_kernel_size=net_opt.get('highpass_kernel_size', 5),
        use_highpass_residual=net_opt.get('use_highpass_residual', True),
        use_reliability_alpha_prior=net_opt.get('use_reliability_alpha_prior', True),
        memory_detach=net_opt.get('memory_detach', True),
        use_alpha_blur=net_opt.get('use_alpha_blur', True),
        # --- loss weights ---
        lambda_content=loss_opt.get('lambda_content', 1.0),
        lambda_phys_temp=loss_opt.get('lambda_phys_temp', 0.6),
        lambda_memory=loss_opt.get('lambda_memory', 0.2),
        lambda_alpha_rel=loss_opt.get('lambda_alpha_rel', 0.5),
        lambda_lf_res=loss_opt.get('lambda_lf_res', 0.8),
        lambda_ssim=loss_opt.get('lambda_ssim', train_opt.get('lambda_ssim', 1.0)),
        lambda_grad=loss_opt.get('lambda_grad', train_opt.get('lambda_grad', 1.0)),
        lambda_alpha_tv=loss_opt.get('lambda_alpha_tv', train_opt.get('lambda_alpha_tv', 1.0)),
        lambda_alpha_ts=loss_opt.get('lambda_alpha_ts', 5.0),
        beta_contrast=loss_opt.get('beta_contrast', 0.5),
        beta_saliency=loss_opt.get('beta_saliency', 0.5),
        # --- online optimizer (HASOP-Prox) ---
        lr_online=optim_opt.get('lr_online', optim_opt.get('lr', 2e-4)),
        enable_online_adaptation=optim_opt.get('enable_online_adaptation', True),
        online_freeze_encoders=optim_opt.get('online_freeze_encoders', True),
        online_update_fusion_only=optim_opt.get('online_update_fusion_only', True),
        allow_encoder_last_block_online=optim_opt.get('allow_encoder_last_block_online', False),
        encoder_online_lr_scale=optim_opt.get('encoder_online_lr_scale', 0.05),
        prox_mu_memory=optim_opt.get('prox_mu_memory', 2e-4),
        prox_mu_decay=optim_opt.get('prox_mu_decay', 2e-4),
        prox_mu_alpha=optim_opt.get('prox_mu_alpha', 8e-4),
        prox_mu_residual=optim_opt.get('prox_mu_residual', 8e-4),
        k_min=optim_opt.get('k_min', 2),
        k_max=optim_opt.get('k_max', 16),
        subspace_refresh_interval=optim_opt.get('subspace_refresh_interval', 3),
        tau_eta_high=optim_opt.get('tau_eta_high', 0.3),
        tau_eta_low=optim_opt.get('tau_eta_low', 0.1),
        tau_mem=optim_opt.get('tau_mem', 0.5),
        tau_loss=optim_opt.get('tau_loss', 0.5),
        tau_q=optim_opt.get('tau_q', 0.3),
        history_ema_alpha=optim_opt.get('history_ema_alpha', 0.99),
        warmup_steps=optim_opt.get('warmup_steps', 20),
        drift_ema_alpha=optim_opt.get('drift_ema_alpha', 0.95),
        loss_ema_alpha=optim_opt.get('loss_ema_alpha', 0.98),
        group_config=optim_opt.get('layer_groups', None),
        update_memory_in_eval=opt.get('val', {}).get('update_memory_in_eval', True),
        reset_memory_per_video=opt.get('val', {}).get('reset_memory_per_video', True),
        grad_clip_norm=train_opt.get('grad_clip_norm', None),
        device=device,
    )

    total_params = sum(p.numel() for p in model.net.parameters())
    logger.info(f'Network parameters: {total_params:,}')
    if model.grad_clip_norm:
        logger.info(f'Gradient clipping: max_norm={model.grad_clip_norm}')

    # --- Initialize EMA (if enabled) ---
    ema_decay = train_opt.get('model_ema_decay', None)
    ema: Optional[ModelEMA] = None
    if ema_decay is not None and ema_decay > 0:
        ema = ModelEMA(model.net, decay=ema_decay)
        logger.info(f'Model EMA enabled: decay={ema_decay}')

    # --- Load Checkpoint (if resuming) ---
    start_iter = load_checkpoint(model, opt, logger, ema=ema)

    # --- Training Configuration ---
    total_iter: int = train_opt['total_iter']
    print_freq: int = opt['logger']['print_freq']
    save_freq: int = opt['logger']['save_checkpoint_freq']
    val_freq: int = opt.get('val', {}).get('val_freq', 5000)

    # --- The Streaming Training Loop ---
    current_iter: int = start_iter
    epoch: int = 0
    data_time_start: float = time.time()

    logger.info(f'Start training from iter {start_iter} to {total_iter}')

    while current_iter < total_iter:
        epoch += 1

        for data in train_loader:
            data_time = time.time() - data_time_start

            # === Check video boundary: reset memory states ===
            is_new_video = data['is_new_video']  # Shape: [B] (boolean tensor)
            if is_new_video.any():
                model.reset_stream()

            # === Extract clip tensors ===
            clip_ir = data['ir']  # Shape: [B, 1, T, H, W]
            clip_vis = data['vis']  # Shape: [B, 1, T, H, W]

            # === Streaming optimization step ===
            iter_start = time.time()
            fused = model.optimize_streaming_step(clip_ir, clip_vis)  # [B, 1, T, H, W]
            iter_time = time.time() - iter_start

            # === Update EMA shadow with the freshly-trained weights ===
            if ema is not None:
                ema.update(model.net)

            current_iter += 1

            # === Logging ===
            if current_iter % print_freq == 0:
                # Get loss values from the last step (recompute for logging)
                loss_dict = model.get_loss_dict(clip_ir, clip_vis)
                # Get HASOP drift statistics
                hasop_summary = model.optimizer.get_summary()
                msg = (
                    f'[Epoch {epoch:03d}] iter: {current_iter:07d} | '
                    f'data_t: {data_time:.3f}s | iter_t: {iter_time:.3f}s | '
                    + ' | '.join(f'{k}: {v:.4f}' for k, v in loss_dict.items())
                    + f' | drift_groups: {int(hasop_summary["n_active_groups"])}'
                    + f'/{int(hasop_summary["n_groups"])}'
                    + f' | total_k: {int(hasop_summary["total_k"])}'
                    + f' | mem_err: {hasop_summary["memory_error"]:.4f}'
                    + f' | q: {hasop_summary["reliability_q"]:.3f}'
                )
                logger.info(msg)

                if tb_writer is not None:
                    for k, v in loss_dict.items():
                        tb_writer.add_scalar(f'train/{k}', v, current_iter)
                    tb_writer.add_scalar('train/data_time', data_time, current_iter)
                    tb_writer.add_scalar('train/iter_time', iter_time, current_iter)
                    # Log HASOP stats
                    for k, v in hasop_summary.items():
                        tb_writer.add_scalar(f'hasop/{k}', v, current_iter)
                    drift_stats = model.optimizer.get_drift_stats()
                    for gname, gstats in drift_stats.items():
                        for sk, sv in gstats.items():
                            tb_writer.add_scalar(f'hasop/{gname}/{sk}', sv, current_iter)

            # === Save Checkpoint ===
            if current_iter % save_freq == 0:
                save_checkpoint(model, opt, current_iter, logger, ema=ema)

            # === Validation ===
            if current_iter % val_freq == 0:
                # Swap EMA shadow into the model so we evaluate the smoothed
                # weights — the spike-free version of training state.
                if ema is not None:
                    ema.apply_shadow(model.net)

                vis_dir = os.path.join(opt['path']['visualization'])
                vis_n = opt.get('val', {}).get('vis_n_samples', 5)
                validate(model, val_loader, current_iter, logger, tb_writer,
                         vis_dir=vis_dir, vis_n_samples=vis_n)

                # Restore live training weights so the next step continues
                # from the actual training trajectory, not the EMA snapshot.
                if ema is not None:
                    ema.restore(model.net)

                model.net.train()
                model.reset_stream()

            # === Check termination ===
            if current_iter >= total_iter:
                break

            data_time_start = time.time()

    # --- Final save ---
    save_checkpoint(model, opt, current_iter, logger, ema=ema)
    logger.info(f'Training complete. Total iterations: {current_iter}')

    if tb_writer is not None:
        tb_writer.close()


if __name__ == '__main__':
    opt = parse_options()

    # Create experiment directories
    for key in ['experiments_root', 'models', 'training_states', 'log', 'visualization']:
        dir_path = opt['path'].get(key)
        if dir_path is not None:
            os.makedirs(dir_path, exist_ok=True)

    train_streaming(opt)
