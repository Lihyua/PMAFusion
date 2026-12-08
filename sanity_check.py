"""Minimal sanity checks for the PMAFusion implementation.

Verifies the seven required behaviors:
  1. Shapes (fused/alpha/memory slots)
  2. Streaming O(1) memory (size constant over 100 clips)
  3. Detach (no historical graph on memory state)
  4. Finite loss + backward
  5. Online mode: encoders frozen / fusion params update / finite anchor drift
  6. No NaNs through forward+loss+backward+step
  7. Local consistency calibration is content-driven and name-invariant

Run: python sanity_check.py
"""

import torch

from models.pmafusion_model import PMAFusionModel
from networks.pmafusion_net import AlphaFusionHead

torch.manual_seed(0)
DEV = torch.device('cpu')
B, T, H, W = 1, 4, 64, 80


def build(**kw):
    return PMAFusionModel(
        in_channels=1, feat_channels=64, mem_channels=64, out_channels=1,
        n_ir_tokens=12, n_vis_tokens=16, n_res_blocks=2, n_heads=4,
        device=DEV, **kw,
    )


def rand_clip():
    return torch.rand(B, 1, T, H, W), torch.rand(B, 1, T, H, W)


def check1_shapes():
    m = build()
    ir, vis = rand_clip()
    fused, alpha, aux = m.net(ir, vis)
    assert tuple(fused.shape) == (B, 1, T, H, W), fused.shape
    assert tuple(alpha.shape) == (B, 1, T, H, W), alpha.shape
    assert tuple(m.net.memory.m_ir.shape) == (B, 64, 12), m.net.memory.m_ir.shape
    assert tuple(m.net.memory.m_vis.shape) == (B, 64, 16), m.net.memory.m_vis.shape
    print('[1] shapes OK:', tuple(fused.shape), tuple(m.net.memory.m_ir.shape),
          tuple(m.net.memory.m_vis.shape))


def check2_streaming_memory():
    m = build()
    sizes = set()
    for i in range(100):
        ir, vis = rand_clip()
        m.optimize_streaming_step(ir, vis)
        sizes.add((m.net.memory.m_ir.numel(), m.net.memory.m_vis.numel()))
    assert len(sizes) == 1, f'memory size changed over stream: {sizes}'
    print('[2] streaming O(1) memory OK over 100 clips:', sizes.pop())


def check3_detach():
    m = build()
    ir, vis = rand_clip()
    m.net.train()
    fused, alpha, aux = m.net(ir, vis)
    assert m.net.memory.m_ir.grad_fn is None, 'm_ir still has grad graph'
    assert m.net.memory.m_vis.grad_fn is None, 'm_vis still has grad graph'
    assert not m.net.memory.m_ir.requires_grad, 'm_ir requires grad after detach'
    print('[3] detach OK: m_ir.grad_fn=None, m_vis.grad_fn=None, requires_grad=False')


def check4_loss_backward():
    m = build()
    ir, vis = rand_clip()
    m.net.train()
    fused, alpha, aux = m.net(ir, vis)
    loss, ld = m.compute_fusion_loss(fused, ir, vis, alpha, aux)
    assert torch.isfinite(loss), loss
    m.optimizer.zero_grad()
    loss.backward()
    n_with_grad = sum(1 for p in m.net.parameters() if p.requires_grad and p.grad is not None)
    print(f'[4] loss finite ({loss.item():.5f}); backward OK; {n_with_grad} params got grads')


def check5_online_freeze_and_update():
    m = build(online_freeze_encoders=True)
    # snapshot encoder + fusion params
    enc_before = {n: p.detach().clone() for n, p in m.net.named_parameters()
                  if n.startswith('ir_encoder') or n.startswith('vis_encoder')}
    fus_before = {n: p.detach().clone() for n, p in m.net.named_parameters()
                  if not (n.startswith('ir_encoder') or n.startswith('vis_encoder'))}
    for _ in range(30):  # warmup is 20; run past it
        ir, vis = rand_clip()
        m.optimize_streaming_step(ir, vis)
    enc_changed = any(not torch.equal(p, enc_before[n])
                      for n, p in m.net.named_parameters() if n in enc_before)
    fus_changed = sum(not torch.equal(p, fus_before[n])
                      for n, p in m.net.named_parameters() if n in fus_before)
    assert not enc_changed, 'encoder params changed in online-frozen mode!'
    assert fus_changed > 0, 'no fusion params updated!'
    drifts = [s.drift_from_anchor for s in m.optimizer.group_states.values()]
    assert all(torch.isfinite(torch.tensor(d)) for d in drifts), drifts
    print(f'[5] online mode OK: encoders frozen, {fus_changed} fusion tensors changed; '
          f'anchor drifts={[round(d,4) for d in drifts]}')


def check6_no_nan():
    m = build()
    for _ in range(5):
        ir, vis = rand_clip()
        fused = m.optimize_streaming_step(ir, vis)
        assert torch.isfinite(fused).all(), 'NaN/Inf in fused output'
        for n, p in m.net.named_parameters():
            assert torch.isfinite(p).all(), f'NaN/Inf in param {n}'
    print('[6] no NaN OK through forward+loss+backward+step')


def check7_local_consistency_is_name_invariant():
    """Regression test: sequence metadata must never affect fusion behavior."""
    head = AlphaFusionHead(
        in_channels=8,
        out_channels=1,
        use_highpass_residual=True,
        use_alpha_blur=True,
    ).to(DEV).eval()
    ir_feat = torch.rand(1, 8, 32, 40, device=DEV)
    vis_feat = torch.rand(1, 8, 32, 40, device=DEV)
    ir = torch.rand(1, 1, 32, 40, device=DEV)
    vis = torch.roll(ir, shifts=5, dims=-1)

    def run_with_metadata(name):
        # Deliberately attach the legacy attribute. Forward must ignore it.
        head.current_sequence_name = name
        with torch.no_grad():
            fused, alpha, _, _ = head(ir_feat, vis_feat, ir, vis)
        return (
            fused.clone(),
            alpha.clone(),
            head.last_local_inconsistency_map.clone(),
        )

    out_named = run_with_metadata('d')
    out_arbitrary = run_with_metadata('completely_different_directory')
    for lhs, rhs in zip(out_named, out_arbitrary):
        assert torch.allclose(lhs, rhs, atol=0.0, rtol=0.0), (
            'directory metadata changed the fusion output'
        )

    with torch.no_grad():
        head(ir_feat, vis_feat, ir, ir)
        aligned_map = head.last_local_inconsistency_map.clone()
        head(ir_feat, vis_feat, ir, vis)
        inconsistent_map = head.last_local_inconsistency_map.clone()
    assert torch.isfinite(inconsistent_map).all(), 'non-finite local consistency map'
    assert inconsistent_map.min() >= 0.0 and inconsistent_map.max() <= 1.0
    assert inconsistent_map.mean() > aligned_map.mean() + 0.1, (
        'local consistency map did not respond to image content'
    )

    head.use_alpha_blur = False
    with torch.no_grad():
        head(ir_feat, vis_feat, ir, vis)
    assert torch.count_nonzero(head.last_local_inconsistency_map) == 0, (
        'global local-consistency switch did not disable correction'
    )
    print('[7] local consistency OK: image-driven, bounded, switchable, name-invariant')


if __name__ == '__main__':
    check1_shapes()
    check2_streaming_memory()
    check3_detach()
    check4_loss_backward()
    check5_online_freeze_and_update()
    check6_no_nan()
    check7_local_consistency_is_name_invariant()
    print('\nALL SANITY CHECKS PASSED')
