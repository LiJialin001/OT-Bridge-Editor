# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

def build_corruption(opt, log, corrupt_type=None):

    if corrupt_type is None: corrupt_type = opt.corrupt

    if 'inpaint' in corrupt_type:
        from .inpaint import build_inpaint_center, build_inpaint_freeform
        mask = corrupt_type.split("-")[1]
        assert mask in ["center", "freeform1020", "freeform2030"]
        if mask == "center":
            method = build_inpaint_center(opt, log, mask)
        elif "freeform" in mask:
            method = build_inpaint_freeform(opt, log, mask)

    elif 'jpeg' in corrupt_type:
        from .jpeg import build_jpeg
        quality_factor = int(corrupt_type.split("-")[1])
        method = build_jpeg(log, quality_factor)

    elif 'sr4x' in corrupt_type:
        from .superresolution import build_sr4x
        sr_filter = corrupt_type.split("-")[1]
        assert sr_filter in ["pool", "bicubic"]
        method = build_sr4x(opt, log, sr_filter, image_size=opt.image_size)

    elif 'blur' in corrupt_type:
        from .blur import build_blur
        kernel = corrupt_type.split("-")[1]
        assert kernel in ["uni", "gauss"]
        method = build_blur(opt, log, kernel)

    elif 'vessel_composite' in corrupt_type:
        # Paper-aligned Vessel-structure Composite Domain:
        # y = Stack(vessel_mask, image_edge * vessel_mask, boundary(vessel_mask)).
        from .vessel_composite import build_vessel_composite_corruption
        method = build_vessel_composite_corruption(opt, log, corrupt_type)

    elif 'medical_structure_prior_v2_color_texture' in corrupt_type:
        # Color-aware lesion structure prior:
        # v1 structure/body/edge overlay + low-frequency lesion color and
        # weak ROI micro-texture cues for endoscopy, dermoscopy, and ultrasound.
        from .medical_structure_prior_v2_color_texture import build_medical_structure_prior_v2_color_texture
        method = build_medical_structure_prior_v2_color_texture(opt, log, corrupt_type)

    elif 'medical_structure_prior' in corrupt_type:
        # General lesion structure prior:
        # DoG texture from reference image + segmentation body/edge overlay,
        # with dilated blanking around the mask boundary to avoid texture leakage.
        from .medical_structure_prior import build_medical_structure_prior
        method = build_medical_structure_prior(opt, log, corrupt_type)

    elif 'dogm_seg_direct' in corrupt_type:
        # DoG + direct segmentation overlay (without seg-edge extraction)
        from .dogm_seg_direct import build_dogm_seg_direct
        method = build_dogm_seg_direct(opt, log, corrupt_type)

    elif 'dogm_seg_dilated' in corrupt_type:
        # DoG + Segmentation edge overlay (with dilated masking)
        from .dogm_seg_dilated import build_dogm_seg_dilated
        method = build_dogm_seg_dilated(opt, log, corrupt_type)

    elif 'dogm_seg' in corrupt_type:
        # DoG + Segmentation edge overlay (with masking)
        from .dogm_seg import build_dogm_seg
        method = build_dogm_seg(opt, log, corrupt_type)

    elif 'dogms' in corrupt_type:
        # DoG (multi-scale) structure prior for general i2i
        from .dogms import build_dogms
        method = build_dogms(opt, log, corrupt_type)

    elif 'segmentation' in corrupt_type:
        # Load segmentation maps from disk
        from .segmentation import build_segmentation
        method = build_segmentation(opt, log, corrupt_type)

    elif 'edge' in corrupt_type:
        # Load edge maps from disk (for edge2img training)
        from .edge import build_edge
        edge_channels = getattr(opt, 'edge_channels', 3)
        method = build_edge(opt, log, corrupt_type, edge_channels=edge_channels)

    elif 'mixture' in corrupt_type:
        method = None #
    else:
        raise RuntimeWarning(f"Unknown corruption: {corrupt_type}!")

    return method
