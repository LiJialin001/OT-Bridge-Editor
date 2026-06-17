import torch

from ot_bridge_editor.composite_domain import VesselCompositeConfig, build_vessel_composite
from ot_bridge_editor.gpg import GPGConfig, GeometricPathGuidance


def test_vessel_composite_shape_and_range():
    image = torch.zeros(2, 3, 32, 32)
    mask = torch.zeros(2, 1, 32, 32)
    mask[:, :, 8:24, 12:20] = 1
    out = build_vessel_composite(image, mask, VesselCompositeConfig(edge_source="mask"))
    assert out.shape == (2, 3, 32, 32)
    assert float(out.min()) >= -1.0
    assert float(out.max()) <= 1.0
    assert out[:, 0].mean() > -1.0
    assert out[:, 2].amax() == 1.0


def test_gpg_preserves_outside_edit_region():
    source = torch.zeros(1, 3, 32, 32)
    source[:, :, :4, :4] = 0.75
    target_mask = torch.zeros(1, 1, 32, 32)
    target_mask[:, :, 12:20, 12:20] = 1
    x = torch.randn(1, 3, 32, 32).clamp(-1, 1)
    guidance = GeometricPathGuidance(
        source,
        target_mask,
        edit_mask=target_mask,
        config=GPGConfig(frequency=1, num_projection_steps=0),
    )
    y = guidance(x, index=0)
    assert torch.allclose(y[:, :, :4, :4], source[:, :, :4, :4])
