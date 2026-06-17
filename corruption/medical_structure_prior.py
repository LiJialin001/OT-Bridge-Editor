# ---------------------------------------------------------------
# Medical structure prior corruption for Seg-Med I2SB.
#
# This generalizes the ICML dogm_seg_dilated idea:
#   1. extract multi-scale DoG texture/edge cues from the source image;
#   2. erase texture inside the lesion mask plus a dilated boundary margin;
#   3. overlay the target lesion structure as mask body and/or boundary.
#
# The margin prevents background texture from leaking across the lesion edge.
# ---------------------------------------------------------------
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize


def _to_u8(x):
    x = (x.clamp(-1, 1) + 1.0) * 127.5
    return x.round().byte().detach().cpu().numpy()


def _from_u8(xu8, device):
    x = torch.from_numpy(xu8.astype(np.float32) / 127.5 - 1.0)
    return x.to(device)


def _multiscale_dog(gray_u8, sigma_pairs, invert_for_dark=True):
    x = gray_u8.astype(np.float32)
    if invert_for_dark:
        x = 255.0 - x
    acc = None
    for s1, s2 in sigma_pairs:
        g1 = cv2.GaussianBlur(x, (0, 0), s1)
        g2 = cv2.GaussianBlur(x, (0, 0), s2)
        dog = np.maximum(g1 - g2, 0.0)
        acc = dog if acc is None else np.maximum(acc, dog)
    return cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _adaptive_binarize(img_u8, block_size=35, C=-8):
    if block_size % 2 == 0:
        block_size += 1
    block_size = max(3, block_size)
    return cv2.adaptiveThreshold(
        img_u8,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        C,
    )


def _postprocess(binary, open_ksize=1, close_ksize=1):
    out = binary
    if open_ksize > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel, iterations=1)
    if close_ksize > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel, iterations=1)
    return out


def _thin_edges(binary, method="skeleton"):
    if method == "skeleton":
        return skeletonize(binary > 127).astype(np.uint8) * 255
    if method == "morph":
        kernel = np.ones((3, 3), np.uint8)
        return cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)
    return binary


def _foreground_binary(seg_u8, auto_polarity=True, foreground_is_white=True, invert_threshold=0.5):
    """Return foreground=255/background=0 for arbitrary binary medical masks."""
    seg_bin = (seg_u8 > 127).astype(np.uint8)
    if auto_polarity:
        # Most lesion/structure masks have foreground as the minority region.
        # If white covers most pixels, treat white as background and invert.
        if float(seg_bin.mean()) > invert_threshold:
            seg_bin = 1 - seg_bin
    elif not foreground_is_white:
        seg_bin = 1 - seg_bin
    return (seg_bin * 255).astype(np.uint8)


def _extract_mask_edge(mask_u8, edge_thickness=3):
    binary = (mask_u8 > 127).astype(np.uint8) * 255
    k = max(1, int(edge_thickness))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)


def _dilate(mask_u8, radius):
    if radius <= 0:
        return mask_u8
    kernel_size = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.dilate(mask_u8, kernel, iterations=1)


def _parse_corrupt_args(corrupt_type):
    cfg = dict(
        ms=[(0.3, 0.8), (0.5, 1.2), (0.8, 2.0)],
        block=35,
        C=-8,
        post_open=1,
        post_close=1,
        invert=1,
        thin="skeleton",
        mode="both",          # edge | mask | both
        overlay="max",        # max | add | or
        texture_weight=1.0,
        edge_weight=1.0,
        seg_weight=0.45,
        dilate_radius=5,      # blank margin around target mask
        edge_thickness=3,
        auto_polarity=1,
        foreground_is_white=1,
        invert_threshold=0.5,
        save=0,
        save_dir=None,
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
        elif k in ("texture_weight", "edge_weight", "seg_weight", "invert_threshold"):
            cfg[k] = float(v)
        elif k in ("dilate_radius", "edge_thickness"):
            cfg[k] = int(v)
    return cfg


def build_medical_structure_prior(opt, log, corrupt_type):
    cfg = _parse_corrupt_args(corrupt_type)
    log.info(
        "[medical_structure_prior] "
        f"mode={cfg['mode']} overlay={cfg['overlay']} dilate_radius={cfg['dilate_radius']} "
        f"texture_weight={cfg['texture_weight']} edge_weight={cfg['edge_weight']} seg_weight={cfg['seg_weight']}"
    )
    log.info("[medical_structure_prior] DoG texture is masked inside target structure + margin before structure overlay")

    debug_dir = None
    counter = 0

    def method(x1, seg=None, *args, **kwargs):
        if seg is None:
            raise ValueError("medical_structure_prior requires segmentation map via seg=...")

        nonlocal debug_dir
        if cfg["save"] and debug_dir is None:
            base_save_dir = cfg["save_dir"] or getattr(opt, "output_dir", None) or getattr(opt, "log_dir", None)
            if base_save_dir:
                debug_dir = Path(base_save_dir) / "medical_structure_prior_debug"
                debug_dir.mkdir(parents=True, exist_ok=True)
            else:
                log.warning("[medical_structure_prior] save=1 but no save directory is available")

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
            dog = _multiscale_dog(gray, cfg["ms"], invert_for_dark=bool(cfg["invert"]))
            dogm_edge = _adaptive_binarize(dog, cfg["block"], cfg["C"])
            dogm_edge = _postprocess(dogm_edge, cfg["post_open"], cfg["post_close"])
            if cfg["thin"] is not None:
                dogm_edge = _thin_edges(dogm_edge, cfg["thin"])
            dogm_edge = np.clip(dogm_edge.astype(np.float32) * cfg["texture_weight"], 0, 255).astype(np.uint8)

            fg = _foreground_binary(
                seg_u8[b, 0],
                auto_polarity=bool(cfg["auto_polarity"]),
                foreground_is_white=bool(cfg["foreground_is_white"]),
                invert_threshold=float(cfg["invert_threshold"]),
            )
            fg_dilated = _dilate(fg, cfg["dilate_radius"])
            background_keep = 255 - fg_dilated
            dogm_masked = cv2.bitwise_and(dogm_edge, background_keep)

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

            if debug_dir is not None:
                try:
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_dog.png"), dog)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_dogm_edge.png"), dogm_edge)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_foreground.png"), fg)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_foreground_dilated.png"), fg_dilated)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_dogm_masked.png"), dogm_masked)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_structure.png"), structure)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_combined.png"), combined)
                except Exception as exc:
                    log.warning(f"[medical_structure_prior] failed to save debug image idx={idx}: {exc}")

            out3 = np.stack([combined, combined, combined], axis=2)
            outs.append(np.transpose(out3, (2, 0, 1)))

        return _from_u8(np.stack(outs, 0), device)

    return method
