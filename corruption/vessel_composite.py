"""Vessel-structure composite domain corruption for OT-Bridge Editor."""

from ot_bridge_editor.composite_domain import VesselCompositeConfig, build_vessel_composite


def _parse_corrupt_args(corrupt_type):
    cfg = {
        "boundary_width": 3,
        "edge_source": "image",
        "auto_polarity": 1,
        "foreground_threshold": 0.5,
    }
    if ":" not in corrupt_type:
        return cfg
    _, argstr = corrupt_type.split(":", 1)
    for kv in argstr.split(";"):
        if not kv.strip() or "=" not in kv:
            continue
        key, value = kv.split("=", 1)
        key = key.strip().lower()
        value = value.strip()
        if key == "boundary_width":
            cfg[key] = int(value)
        elif key == "edge_source":
            cfg[key] = value
        elif key == "auto_polarity":
            cfg[key] = int(value)
        elif key in ("foreground_threshold", "threshold"):
            cfg["foreground_threshold"] = float(value)
    return cfg


def build_vessel_composite_corruption(opt, log, corrupt_type):
    cfg = _parse_corrupt_args(corrupt_type)
    composite_cfg = VesselCompositeConfig(
        boundary_width=cfg["boundary_width"],
        edge_source=cfg["edge_source"],
        auto_polarity=bool(cfg["auto_polarity"]),
        foreground_threshold=float(cfg["foreground_threshold"]),
    )
    log.info(
        "[vessel_composite] "
        f"edge_source={composite_cfg.edge_source} "
        f"boundary_width={composite_cfg.boundary_width} "
        f"auto_polarity={composite_cfg.auto_polarity}"
    )

    def method(x1, seg=None, *args, **kwargs):
        del args, kwargs
        if seg is None:
            raise ValueError("vessel_composite requires a vessel segmentation mask via seg=...")
        return build_vessel_composite(x1, seg.to(x1.device), config=composite_cfg)

    return method
