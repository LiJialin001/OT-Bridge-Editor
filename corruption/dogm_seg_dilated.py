# ---------------------------------------------------------------
# DoG-multiscale + Segmentation edge overlay corruption (with dilated mask)
# 使用dogm图像叠加基于分割图计算的血管边缘图
# 使用膨胀后的分割图进行mask，确保血管边缘附近是干净的
# ---------------------------------------------------------------
import numpy as np
import torch
import cv2
from skimage.morphology import skeletonize
from pathlib import Path

# ---------- helpers: tensor<->uint8 ----------
def _to_u8(x):
    # x: [-1,1] float tensor -> uint8 numpy
    x = (x.clamp(-1, 1) + 1.0) * 127.5
    return x.round().byte().detach().cpu().numpy()

def _from_u8(xu8, device):
    # uint8 numpy -> [-1,1] float tensor
    x = torch.from_numpy(xu8.astype(np.float32) / 127.5 - 1.0)
    return x.to(device)

# ---------- dogm edge detection ----------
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

def _adaptive_binarize(img_u8, block_size=35, C=-4):
    if block_size % 2 == 0:
        block_size += 1
    if block_size < 3:
        block_size = 3
    return cv2.adaptiveThreshold(
        img_u8, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        block_size, C
    )

def _postprocess(binary, open_ksize=3, close_ksize=3):
    out = binary
    if open_ksize > 0:
        k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k1, iterations=1)
    if close_ksize > 0:
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k2, iterations=1)
    return out

def _thin_edges(binary, method='skeleton'):
    """细化边缘
    method: 'skeleton' - 骨架化, 'morph' - 形态学细化
    """
    if method == 'skeleton':
        # 使用骨架化算法
        binary_bool = binary > 127
        skeleton = skeletonize(binary_bool)
        return (skeleton.astype(np.uint8) * 255)
    elif method == 'morph':
        # 使用形态学细化
        kernel = np.ones((3, 3), np.uint8)
        thinned = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)
        return thinned
    return binary

# ---------- segmentation edge extraction ----------
def _extract_seg_edge(seg_u8, edge_thickness=1):
    """
    从分割图提取血管边缘
    seg_u8: uint8 numpy array, 255=血管, 0=背景
    edge_thickness: 边缘粗细（像素）
    返回: uint8 边缘图
    """
    # 如果是白底黑血管，先反转
    # 假设输入已经是正确的（黑底白血管），255=血管
    binary = (seg_u8 > 127).astype(np.uint8) * 255
    
    # 使用形态学梯度提取边缘
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_thickness, edge_thickness))
    edge = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)
    
    return edge

def _match_edge_thickness(ref_edge_u8, target_edge_u8):
    """
    调整target边缘粗细以匹配ref边缘
    ref_edge_u8: 参考边缘图（dogm）
    target_edge_u8: 目标边缘图（分割）
    返回: 调整后的目标边缘图
    """
    # 估计ref边缘的平均厚度
    # 方法：计算边缘连通分量的平均宽度
    _, ref_binary = cv2.threshold(ref_edge_u8, 127, 255, cv2.THRESH_BINARY)
    
    # 使用距离变换估计边缘厚度
    dist_transform = cv2.distanceTransform(ref_binary, cv2.DIST_L2, 3)
    avg_thickness = np.mean(dist_transform[dist_transform > 0])
    
    # 根据估计的厚度调整target边缘
    if avg_thickness < 1.5:
        # 细边缘：骨架化
        target_edge_u8 = _thin_edges(target_edge_u8, method='skeleton')
    elif avg_thickness < 2.5:
        # 中等边缘：轻微膨胀
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        target_edge_u8 = cv2.dilate(target_edge_u8, kernel, iterations=1)
    else:
        # 粗边缘：膨胀
        kernel_size = int(avg_thickness)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        target_edge_u8 = cv2.dilate(target_edge_u8, kernel, iterations=1)
    
    return target_edge_u8

# ---------- parser ----------
def _parse_corrupt_args(corrupt_type):
    """
    支持以下形式：
      dogm_seg_dilated
      dogm_seg_dilated:ms=0.3,0.8|0.5,1.2;match_thick=1;overlay=max;dilate_radius=5
    
    参数:
      - ms: dogm的sigma范围
      - match_thick: 是否匹配边缘粗细（1=是，0=否）
      - overlay: 叠加方式 ('max', 'add', 'or')
      - edge_weight: 分割边缘的权重（0-1）
      - dilate_radius: 分割图膨胀半径（像素），用于mask时确保血管边缘附近干净
    """
    cfg = dict(
        ms=[(0.3, 0.8), (0.5, 1.2), (0.8, 2.0)],
        block=35, 
        C=-8,
        post_open=1, 
        post_close=1,
        invert=1,
        thin='skeleton',
        match_thick=True,  # 是否匹配边缘粗细
        overlay='max',     # 叠加方式
        edge_weight=1.0,   # 分割边缘权重
        dilate_radius=4,   # 分割图膨胀半径，用于mask
        save=1,             # 是否保存debug图（dog/dogm等）
        save_dir=None,      # 保存目录（默认使用 opt.output_dir）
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
        elif k == "invert":
            cfg["invert"] = int(v)
        elif k == "thin":
            cfg["thin"] = None if v.lower() == "none" else v
        elif k == "match_thick":
            cfg["match_thick"] = bool(int(v))
        elif k == "overlay":
            cfg["overlay"] = v
        elif k == "edge_weight":
            cfg["edge_weight"] = float(v)
        elif k == "dilate_radius":
            cfg["dilate_radius"] = int(v)
        elif k in ("save", "save_debug", "save_dogm"):
            cfg["save"] = int(v)
        elif k in ("save_dir", "debug_dir", "out_dir", "output_dir"):
            cfg["save_dir"] = v
    
    return cfg

# ---------- builder ----------
def build_dogm_seg_dilated(opt, log, corrupt_type):
    """
    构建dogm_seg_dilated corruption方法
    需要同时接收clean image和segmentation map
    使用膨胀后的分割图进行mask，确保血管边缘附近是干净的
    """
    cfg = _parse_corrupt_args(corrupt_type)
    log.info(f"[dogm_seg_dilated] ms={cfg['ms']} thin={cfg['thin']}")
    log.info(f"[dogm_seg_dilated] match_thick={cfg['match_thick']} overlay={cfg['overlay']} edge_weight={cfg['edge_weight']}")
    log.info(f"[dogm_seg_dilated] dilate_radius={cfg['dilate_radius']}")
    log.info(f"[dogm_seg_dilated] 使用膨胀后的分割图mask消除血管区域及边缘附近的DoG边缘，保留背景区域的边缘")
    if cfg["save"]:
        log.info("[dogm_seg_dilated] debug保存已开启：会保存 DoG 归一化图与 dogm 二值边缘图")

    # debug保存目录：懒初始化（避免外部脚本在 build_corruption 之后才设置 opt.output_dir）
    debug_dir = None
    counter = 0  # batch内全局计数（用于文件名）

    def method(x1, seg=None, *args, **kwargs):
        """
        x1: torch.FloatTensor, [B,3,H,W], range [-1,1], RGB clean image
        seg: torch.FloatTensor, [B,1,H,W], range [-1,1], segmentation map
             (假设黑色=背景，白色=血管，即黑底白血管格式)
        return x0: same shape/range as x1
        """
        if seg is None:
            raise ValueError("dogm_seg_dilated requires segmentation map! Please provide seg parameter.")
        
        nonlocal debug_dir
        if cfg["save"] and debug_dir is None:
            base_save_dir = cfg["save_dir"] or getattr(opt, "output_dir", None)
            if base_save_dir:
                debug_dir = Path(base_save_dir) / "dogm_debug"
                debug_dir.mkdir(parents=True, exist_ok=True)
            else:
                # 不让debug保存影响主流程
                log.warning("[dogm_seg_dilated] save=1 但未提供保存目录：请设置 opt.output_dir 或在 corrupt_type 里传 save_dir=...")

        device = x1.device
        x1_u8 = _to_u8(x1)                # [B,3,H,W] uint8
        seg_u8 = _to_u8(seg)              # [B,1,H,W] uint8
        
        nonlocal counter
        outs = []
        for b in range(x1_u8.shape[0]):
            idx = counter
            counter += 1

            # 1. 生成dogm边缘图
            img = np.transpose(x1_u8[b], (1, 2, 0))  # HWC RGB
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            
            dog = _multiscale_dog(gray, cfg["ms"], invert_for_dark=bool(cfg["invert"]))
            dogm_edge = _adaptive_binarize(dog, cfg["block"], cfg["C"])
            dogm_edge = _postprocess(dogm_edge, cfg["post_open"], cfg["post_close"])
            
            # 可选：细化dogm边缘
            if cfg["thin"] is not None:
                dogm_edge = _thin_edges(dogm_edge, cfg["thin"])
            
            # 2. 使用膨胀后的分割图mask保留背景区域的DoG纹理
            seg_img = seg_u8[b, 0]  # HW, single channel
            # seg是黑底白血管格式（背景=0，血管=255）
            
            # 对分割图进行膨胀，扩大血管区域，确保血管边缘附近也被mask掉
            if cfg["dilate_radius"] > 0:
                kernel_size = cfg["dilate_radius"] * 2 + 1  # 确保是奇数
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
                seg_dilated = cv2.dilate(seg_img, kernel, iterations=1)
            else:
                seg_dilated = seg_img
            
            # 创建背景mask（背景区域=255，血管区域=0）
            # 使用膨胀后的分割图，这样血管边缘附近也会被mask掉
            background_mask = 255 - seg_dilated  # 反转：背景=255，血管+边缘附近=0

            # 保留背景区域的dogm边缘，消除血管区域及边缘附近的边缘
            dogm_edge_masked = cv2.bitwise_and(dogm_edge, background_mask)

            # debug保存：保存 DoG 归一化图 + dogm 边缘（mask前/后）
            if debug_dir is not None:
                try:
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_dog.png"), dog)  # 灰度
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_dogm_edge.png"), dogm_edge)  # 二值边缘
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_dogm_edge_masked.png"), dogm_edge_masked)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_background_mask.png"), background_mask)
                except Exception as e:
                    # 不让debug保存影响主流程
                    log.warning(f"[dogm_seg_dilated] 保存debug图失败 idx={idx}: {e}")
            
            # 3. 从分割图提取血管边缘（使用原始分割图，不膨胀）
            # seg_img已经是黑底白血管格式（血管=255），直接用于边缘提取
            seg_edge = _extract_seg_edge(seg_img, edge_thickness=3)
            
            # 4. 匹配边缘粗细
            if cfg["match_thick"]:
                seg_edge = _match_edge_thickness(dogm_edge_masked, seg_edge)
            
            # 5. 叠加两个边缘图（使用masked后的dogm边缘）
            if cfg["overlay"] == 'max':
                # 取最大值（先转float避免溢出）
                seg_edge_weighted = np.clip(seg_edge.astype(np.float32) * cfg["edge_weight"], 0, 255).astype(np.uint8)
                combined = np.maximum(dogm_edge_masked, seg_edge_weighted)
            elif cfg["overlay"] == 'add':
                # 加权相加后clip
                combined = np.clip(
                    dogm_edge_masked.astype(np.float32) + seg_edge.astype(np.float32) * cfg["edge_weight"],
                    0, 255
                ).astype(np.uint8)
            elif cfg["overlay"] == 'or':
                # 逻辑或
                combined = cv2.bitwise_or(dogm_edge_masked, seg_edge)
            else:
                combined = np.maximum(dogm_edge_masked, seg_edge)

            if debug_dir is not None:
                try:
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_seg_edge.png"), seg_edge)
                    cv2.imwrite(str(debug_dir / f"{idx:06d}_combined.png"), combined)
                except Exception as e:
                    log.warning(f"[dogm_seg_dilated] 保存debug图失败 idx={idx}: {e}")
            
            # 转换为3通道
            out3 = np.stack([combined, combined, combined], axis=2)  # HWC
            outs.append(np.transpose(out3, (2, 0, 1)))  # CHW
        
        x0_u8 = np.stack(outs, 0)  # B,C,H,W uint8
        x0 = _from_u8(x0_u8, device)  # [-1,1]
        return x0

    return method

