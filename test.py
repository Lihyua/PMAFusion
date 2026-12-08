"""Prequential PMAFusion inference and test-time adaptation.

For each clip the fused frames are produced with the current parameters first;
only then are those parameters updated.  MAM state is advanced exactly once.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.pmafusion_model import PMAFusionModel


EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def natural_key(value):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', str(value))]


def build_model(opt, device):
    net = opt['network']
    train_opt = opt.get('train', {})
    loss = train_opt.get('loss', opt.get('loss', {}))
    optim = train_opt.get('optim', opt.get('online', {}))
    return PMAFusionModel(
        in_channels=net.get('in_channels', 1),
        feat_channels=net.get('feat_channels', 64),
        mem_channels=net.get('mem_channels', 64),
        out_channels=net.get('out_channels', 1),
        n_ir_tokens=net.get('n_ir_tokens', 12),
        n_vis_tokens=net.get('n_vis_tokens', 16),
        n_res_blocks=net.get('n_res_blocks', 4),
        n_heads=net.get('n_heads', 4),
        vis_token_downsample=net.get('vis_token_downsample', 4),
        lambda_min_ir=net.get('lambda_min_ir', 0.80),
        lambda_max_ir=net.get('lambda_max_ir', 0.98),
        lambda_min_vis=net.get('lambda_min_vis', 0.20),
        lambda_max_vis=net.get('lambda_max_vis', 0.75),
        residual_kappa=net.get('residual_kappa', 0.05),
        highpass_kernel_size=net.get('highpass_kernel_size', 5),
        use_highpass_residual=net.get('use_highpass_residual', True),
        use_reliability_alpha_prior=net.get('use_reliability_alpha_prior', True),
        memory_detach=net.get('memory_detach', True),
        use_alpha_blur=net.get('use_alpha_blur', True),
        lambda_content=loss.get('lambda_content', 1.0),
        lambda_phys_temp=loss.get('lambda_phys_temp', 0.6),
        lambda_memory=loss.get('lambda_memory', 0.2),
        lambda_alpha_rel=loss.get('lambda_alpha_rel', 0.5),
        lambda_lf_res=loss.get('lambda_lf_res', 0.8),
        lambda_ssim=loss.get('lambda_ssim', 1.0),
        lambda_grad=loss.get('lambda_grad', 1.0),
        lambda_alpha_tv=loss.get('lambda_alpha_tv', 1.0),
        lambda_alpha_ts=loss.get('lambda_alpha_ts', 5.0),
        beta_contrast=loss.get('beta_contrast', 0.5),
        beta_saliency=loss.get('beta_saliency', 0.5),
        lr_online=optim.get('lr_online', 2e-4),
        enable_online_adaptation=optim.get('enable_online_adaptation', True),
        online_freeze_encoders=optim.get('online_freeze_encoders', True),
        online_update_fusion_only=optim.get('online_update_fusion_only', True),
        allow_encoder_last_block_online=optim.get(
            'allow_encoder_last_block_online', False
        ),
        encoder_online_lr_scale=optim.get('encoder_online_lr_scale', 0.05),
        prox_mu_memory=optim.get('prox_mu_memory', 2e-4),
        prox_mu_decay=optim.get('prox_mu_decay', 2e-4),
        prox_mu_alpha=optim.get('prox_mu_alpha', 2e-3),
        prox_mu_residual=optim.get('prox_mu_residual', 2e-3),
        k_min=optim.get('k_min', 2),
        k_max=optim.get('k_max', 16),
        subspace_refresh_interval=optim.get('subspace_refresh_interval', 3),
        tau_eta_high=optim.get('tau_eta_high', 0.3),
        tau_eta_low=optim.get('tau_eta_low', 0.1),
        tau_mem=optim.get('tau_mem', 0.8),
        tau_loss=optim.get('tau_loss', 0.5),
        tau_q=optim.get('tau_q', 0.5),
        history_ema_alpha=optim.get('history_ema_alpha', 0.995),
        warmup_steps=optim.get('warmup_steps', 20),
        drift_ema_alpha=optim.get('drift_ema_alpha', 0.95),
        loss_ema_alpha=optim.get('loss_ema_alpha', 0.98),
        grad_clip_norm=train_opt.get('grad_clip_norm', 1.0),
        device=device,
    )


def load_checkpoint(model, path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    if 'state_dict' in state:
        state = state['state_dict']
    # The production network preserves its published module and parameter
    # names, so the released checkpoint must load exactly.
    model.net.load_state_dict(state, strict=True)
    model.optimizer.reset_anchor()


def list_frames(folder):
    return sorted(
        [p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS],
        key=natural_key,
    )


def load_clip(ir_paths, vis_paths, device):
    ir_frames, vis_frames = [], []
    for ir_path, vis_path in zip(ir_paths, vis_paths):
        ir = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
        vis = cv2.imread(str(vis_path), cv2.IMREAD_GRAYSCALE)
        if ir is None or vis is None:
            raise FileNotFoundError(f'Failed to read {ir_path} or {vis_path}')
        if ir.shape != vis.shape:
            ir = cv2.resize(ir, (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_LINEAR)
        ir_frames.append(ir.astype(np.float32) / 255.0)
        vis_frames.append(vis.astype(np.float32) / 255.0)
    ir = torch.from_numpy(np.stack(ir_frames)).unsqueeze(0).unsqueeze(0).to(device)
    vis = torch.from_numpy(np.stack(vis_frames)).unsqueeze(0).unsqueeze(0).to(device)
    return ir, vis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', required=True)
    parser.add_argument(
        '--checkpoint',
        default=str(ROOT / 'weights' / 'pmafusion.pth'),
        help='Checkpoint path (default: weights/pmafusion.pth).',
    )
    parser.add_argument('--ir-dir', default=None)
    parser.add_argument('--vis-dir', default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--online-mode', choices=['hasop', 'sgd', 'none'], default=None)
    parser.add_argument('--clip-len', type=int, default=4)
    parser.add_argument('--device', default=None)
    parser.add_argument(
        '--reset-model-per-sequence',
        action='store_true',
        help=(
            'Reload the checkpoint and reset the online optimizer before every '
            'sequence. Use this when directories contain independent videos.'
        ),
    )
    args = parser.parse_args()

    with open(args.opt, 'r', encoding='utf-8') as handle:
        opt = yaml.safe_load(handle)
    test = opt.get('test', {})
    ir_root = Path(args.ir_dir or test['dataroot_ir'])
    vis_root = Path(args.vis_dir or test['dataroot_vis'])
    output = Path(args.output or opt.get('output_dir', 'results/PMAFusion_Test'))
    online_mode = args.online_mode or opt.get('online_mode', 'hasop')
    device = torch.device(args.device or opt.get('device', 'cuda:0'))

    torch.manual_seed(42)
    np.random.seed(42)
    model = build_model(opt, device)
    load_checkpoint(model, args.checkpoint, device)
    output.mkdir(parents=True, exist_ok=True)

    sgd = None
    if online_mode == 'sgd':
        sgd = torch.optim.SGD(
            [p for p in model.net.parameters() if p.requires_grad],
            lr=opt.get('online', {}).get('lr_online', 2e-4),
        )

    ir_sequences = {p.name: p for p in ir_root.iterdir() if p.is_dir()}
    vis_sequences = {p.name: p for p in vis_root.iterdir() if p.is_dir()}
    names = sorted(set(ir_sequences) & set(vis_sequences), key=natural_key)
    if not names:
        raise RuntimeError('No common IR/VIS sequence directories found')

    log_rows = []
    total_frames = 0
    total_seconds = 0.0
    for sequence_index, sequence in enumerate(names):
        if args.reset_model_per_sequence and sequence_index > 0:
            # Independent videos must not inherit HASOP parameter/history updates
            # from the preceding video. Rebuilding also clears all optimizer and
            # temporal state without changing the model implementation.
            model = build_model(opt, device)
            load_checkpoint(model, args.checkpoint, device)
            if online_mode == 'sgd':
                sgd = torch.optim.SGD(
                    [p for p in model.net.parameters() if p.requires_grad],
                    lr=opt.get('online', {}).get('lr_online', 2e-4),
                )
        model.reset_stream()  # weights/history persist; frame state does not
        ir_paths = list_frames(ir_sequences[sequence])
        vis_paths = list_frames(vis_sequences[sequence])
        count = min(len(ir_paths), len(vis_paths))
        sequence_output = output / sequence
        sequence_output.mkdir(parents=True, exist_ok=True)

        for start in range(0, count, args.clip_len):
            end = min(start + args.clip_len, count)
            clip_ir, clip_vis = load_clip(
                ir_paths[start:end], vis_paths[start:end], device
            )
            begin = time.perf_counter()
            if online_mode == 'hasop':
                fused = model.optimize_streaming_step(clip_ir, clip_vis)
                loss_value = model.optimizer._current_loss
            elif online_mode == 'sgd':
                model.net.train()
                fused, alpha, aux = model.net(clip_ir, clip_vis)
                loss, _ = model.compute_fusion_loss(fused, clip_ir, clip_vis, alpha, aux)
                sgd.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.net.parameters() if p.requires_grad], 1.0
                )
                sgd.step()
                fused = fused.detach()
                loss_value = float(loss.detach())
            else:
                model.net.eval()
                with torch.no_grad():
                    fused, _, _ = model.net(clip_ir, clip_vis)
                loss_value = float('nan')
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - begin
            total_seconds += elapsed

            frames = fused[0, 0].detach().cpu().numpy()
            for offset, frame in enumerate(frames):
                # Preserve the source stem so external fusion-metric suites can
                # match IR/VIS/Fused frames without dataset-specific renaming.
                source_stem = vis_paths[start + offset].stem
                cv2.imwrite(
                    str(sequence_output / f'{source_stem}.png'),
                    (np.clip(frame, 0.0, 1.0) * 255.0).round().astype(np.uint8),
                )
            total_frames += len(frames)
            log_rows.append({
                'sequence': sequence,
                'start_frame': start,
                'end_frame': end - 1,
                'loss': loss_value,
                'seconds': elapsed,
                'online_mode': online_mode,
            })

    with open(output / 'online_log.csv', 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)
    metadata = {
        'online_mode': online_mode,
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'config': str(Path(args.opt).resolve()),
        'ir_dir': str(ir_root.resolve()),
        'vis_dir': str(vis_root.resolve()),
        'frames': total_frames,
        'seconds': total_seconds,
        'fps': total_frames / max(total_seconds, 1e-12),
        'seed': 42,
        'reset_model_per_sequence': args.reset_model_per_sequence,
    }
    with open(output / 'metadata.json', 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
