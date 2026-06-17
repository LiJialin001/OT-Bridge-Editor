# ---------------------------------------------------------------
# Color + texture medical structure prior for Seg-Med I2SB.
#
# v1 intentionally removes lesion-region texture before adding a binary
# structure overlay. That protects geometry, but leaves color-rich modalities
# with a very low-information conditioning image. This v2 keeps the same
# structure body/edge channel, while adding only low-frequency lesion color and
# weak synthetic/DoG micro-texture inside the ROI.
# ---------------------------------------------------------------
from pathlib import Path

import cv2
import numpy as np
import torch

from .medical_structure_prior import (
    _adaptive_binarize,
    _dilate,
    _extract_mask_edge,
    _foreground_binary,
    _from_u8,
    _multiscale_dog,
    _postprocess,
    _thin_edges,
    _to_u8,
)


def _parse_corrupt_args(corrupt_type):
    cfg = dict(
        ms=[(0.3, 0.8), (0.5, 1.2), (0.8, 2.0)],
        block=35,
        C=-8,
        post_open=1,
        post_close=1,
        invert=1,
        thin="skeleton",
        mode="both",
        overlay="max",
        texture_weight=0.85,
        edge_weight=0.9,
        seg_weight=0.28,
        dilate_radius=5,
        edge_thickness=3,
        auto_polarity=1,
        foreground_is_white=1,
        invert_threshold=0.5,
        color_sigma=9.0,
        color_weight=0.78,
        background_color_weight=0.12,
        chroma_boost=1.08,
        roi_texture_weight=0.16,
        roi_noise=0.018,
        speckle_weight=0.05,
        soft_mask_sigma=2.0,
        gray_saturation_threshold=18.0,
        save=0,
        save_dir=None,
        noise_seed=20260616,
    )
    if ":" not in corrupt_type:
        return cfg

    _, argstr = corrupt_type.split(":", 1)
    for kv in argstr.split(";"):
        if not kv.strip() or "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        k = k.strip().lower()
        v = v.strip()
        if k == "ms":
            pairs = []
            for token in v.split("|"):
                a, b = token.split(",")
                pairs.append((float(a), float(b)))
            cfg["ms"] = pairs
        elif k == "block":
            cfg["block"] = int(v)
        elif k == "c":
            cfg["C"] = int(v)
        elif k == "post":
            a, b = v.split(",")
            cfg["post_open"] = int(a)
            cfg["post_close"] = int(b)
        elif k in ("invert", "auto_polarity", "foreground_is_white", "save", "save_debug"):
            cfg["save" if k == "save_debug" else k] = int(v)
        elif k in ("thin", "mode", "overlay", "save_dir", "debug_dir", "out_dir", "output_dir"):
            cfg["save_dir" if k in ("debug_dir", "out_dir", "output_dir") else k] = None if v == "none" else v
        elif k in (
            "texture_weight",
            "edge_weight",
            "seg_weight",
            "invert_threshold",
            "color_sigma",
            "color_weight",
            "background_color_weight",
            "chroma_boost",
            "roi_texture_weight",
            "roi_noise",
            "speckle_weight",
            "soft_mask_sigma",
            "gray_saturation_threshold",
        ):
            cfg[k] = float(v)
        elif k in ("dilate_radius", "edge_thickness", "noise_seed"):
            cfg[k] = int(v)
    return cfg


def _soft_mask(mask_u8, sigma):
    mask = (mask_u8.astype(np.float32) / 255.0)[..., None]
    if sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigma)
        if mask.ndim == 2:
            mask = mask[..., None]
    return np.clip(mask, 0.0, 1.0)


def _boost_saturation(rgb_u8, factor):
    if abs(factor - 1.0) < 1e-6:
        return rgb_u8
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def _is_gray_modality(img_rgb, fg_u8, saturation_threshold):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    roi = fg_u8 > 127
    if roi.any():
        sat = float(hsv[..., 1][roi].mean())
    else:
        sat = float(hsv[..., 1].mean())
    channel_gap = np.mean(np.abs(img_rgb[..., 0].astype(np.float32) - img_rgb[..., 1].astype(np.float32)))
    channel_gap += np.mean(np.abs(img_rgb[..., 1].astype(np.float32) - img_rgb[..., 2].astype(np.float32)))
    channel_gap *= 0.5
    return sat < saturation_threshold and channel_gap < saturation_threshold


def _make_structure_prior(gray, seg_u8, cfg):
    dog = _multiscale_dog(gray, cfg["ms"], invert_for_dark=bool(cfg["invert"]))
    dogm_edge = _adaptive_binarize(dog, cfg["block"], cfg["C"])
    dogm_edge = _postprocess(dogm_edge, cfg["post_open"], cfg["post_close"])
    if cfg["thin"] is not None:
        dogm_edge = _thin_edges(dogm_edge, cfg["thin"])
    dogm_edge = np.clip(dogm_edge.astype(np.float32) * cfg["texture_weight"], 0, 255).astype(np.uint8)

    fg = _foreground_binary(
        seg_u8,
        auto_polarity=bool(cfg["auto_polarity"]),
        foreground_is_white=bool(cfg["foreground_is_white"]),
        invert_threshold=float(cfg["invert_threshold"]),
    )
    fg_dilated = _dilate(fg, cfg["dilate_radius"])
    dogm_masked = cv2.bitwise_and(dogm_edge, 255 - fg_dilated)

    edge = _extract_mask_edge(fg, cfg["edge_thickness"])
    edge_weighted = np.clip(edge.astype(np.float32) * cfg["edge_weight"], 0, 255).astype(np.uint8)
    body_weighted = np.clip(fg.astype(np.float32) * cfg["seg_weight"], 0, 255).astype(np.uint8)
    if cfg["mode"] == "edge":
        structure = edge_weighted
    elif cfg["mode"] == "mask":
        structure = body_weighted
    else:
        structure = np.maximum(body_weighted, edge_weighted)

    if cfg["overlay"] == "add":
        combined = np.clip(dogm_masked.astype(np.float32) + structure.astype(np.float32), 0, 255).astype(np.uint8)
    elif cfg["overlay"] == "or":
        combined = cv2.bitwise_or(dogm_masked, structure)
    else:
        combined = np.maximum(dogm_masked, structure)
    return dog, dogm_edge, fg, fg_dilated, dogm_masked, structure, combined


def build_medical_structure_prior_v2_color_texture(opt, log, corrupt_type):
    cfg = _parse_corrupt_args(corrupt_type)
    log.info(
        "[medical_structure_prior_v2_color_texture] "
        f"mode={cfg['mode']} overlay={cfg['overlay']} dilate_radius={cfg['dilate_radius']} "
        f"seg_weight={cfg['seg_weight']} edge_weight={cfg['edge_weight']} texture_weight={cfg['texture_weight']} "
        f"color_weight={cfg['color_weight']} roi_texture_weight={cfg['roi_texture_weight']}"
    )
    log.info(
        "[medical_structure_prior_v2_color_texture] Adds low-frequency ROI color, "
        "weak micro-texture, and v1 body/edge geometry."
    )

    debug_dir = None
    counter = 0

    def method(x1, seg=None, *args, **kwargs):
        if seg is None:
            raise ValueError("medical_structure_prior_v2_color_texture requires segmentation map via seg=...")

        nonlocal debug_dir
        if cfg["save"] and debug_dir is None:
            base_save_dir = cfg["save_dir"] or getattr(opt, "output_dir", None) or getattr(opt, "log_dir", None)
            if base_save_dir:
                debug_dir = Path(base_save_dir) / "medical_structure_prior_v2_debug"
                debug_dir.mkdir(parents=True, exist_ok=True)
            else:
                log.warning("[medical_structure_prior_v2_color_texture] save=1 but no save directory is available")

        device = x1.device
        x1_u8 = _to_u8(x1)
        seg_u8 = _to_u8(seg)

        nonlocal counter
        outs = []
        for b in range(x1_u8.shape[0]):
            idx = counter
            counter += 1

            img = np.transpose(x1_u8[b], (1, 2, 0))
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            dog, dogm_edge, fg, fg_dilated, dogm_masked, structure, combined = _make_structure_prior(
                gray, seg_u8[b, 0], cfg
            )

            base_rgb = np.repeat(combined[..., None], 3, axis=2).astype(np.float32)
            low_rgb = cv2.GaussianBlur(img, (0, 0), float(cfg["color_sigma"]))
            low_rgb = _boost_saturation(low_rgb, float(cfg["chroma_boost"])).astype(np.float32)

            soft_fg = _soft_mask(fg, float(cfg["soft_mask_sigma"]))
            gray_modality = _is_gray_modality(img, fg, float(cfg["gray_saturation_threshold"]))

            roi_texture = cv2.GaussianBlur(dog.astype(np.float32), (0, 0), 0.7)
            roi_texture = np.repeat(roi_texture[..., None], 3, axis=2)
            roi_texture = (roi_texture - 127.5) * float(cfg["roi_texture_weight"])

            rng = np.random.default_rng(int(cfg["noise_seed"]) + idx)
            noise = rng.normal(0.0, 255.0 * float(cfg["roi_noise"]), size=img.shape).astype(np.float32)
            noise = cv2.GaussianBlur(noise, (0, 0), 0.65)

            if gray_modality:
                low_gray = cv2.cvtColor(low_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
                speckle = rng.normal(0.0, 255.0 * float(cfg["speckle_weight"]), size=low_gray.shape).astype(np.float32)
                speckle = cv2.GaussianBlur(speckle, (0, 0), 0.5)
                roi_rgb = np.repeat((low_gray + speckle)[..., None], 3, axis=2)
            else:
                roi_rgb = low_rgb + roi_texture + noise

            roi_rgb = np.clip(roi_rgb, 0, 255)
            prior = base_rgb * (1.0 - float(cfg["background_color_weight"])) + low_rgb * float(cfg["background_color_weight"])
            lesion_prior = base_rgb * (1.0 - float(cfg["color_weight"])) + roi_rgb * float(cfg["color_weight"])
            prior = prior * (1.0 - soft_fg) + lesion_prior * soft_fg

            structure_rgb = np.repeat(structure[..., None], 3, axis=2).astype(np.float32)
            if cfg["overlay"] == "add":
                prior = np.clip(prior + structure_rgb, 0, 255)
            else:
                prior = np.maximum(prior, structure_rgb)
            prior = np.clip(prior, 0, 255).astype(np.uint8)

            if debug_dir is not None:
                try:
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_dog.png"), dog)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_dogm_edge.png"), dogm_edge)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_foreground.png"), fg)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_foreground_dilated.png"), fg_dilated)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_dogm_masked.png"), dogm_masked)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_structure.png"), structure)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_combined_v1.png"), combined)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_low_rgb.png"), cv2.cvtColor(low_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_prior_v2.png"), cv2.cvtColor(prior, cv2.COLOR_RGB2BGR))
                except Exception as exc:
                    log.warning(f"[medical_structure_prior_v2_color_texture] failed to save debug image idx={idx}: {exc}")

            outs.append(np.transpose(prior, (2, 0, 1)))

        return _from_u8(np.stack(outs, 0), device)

    return method
