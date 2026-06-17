# ---------------------------------------------------------------
# DoG-multiscale + Segmentation edge overlay corruption
# 使用dogm图像叠加基于分割图计算的血管边缘图
# ---------------------------------------------------------------
import numpy as np
import torch
import cv2
from skimage.morphology import skeletonize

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
    positive_dist = dist_transform[dist_transform > 0]
    if positive_dist.size == 0:
        # 参考边缘为空时无法估计厚度，保持原始target边缘
        return target_edge_u8
    avg_thickness = float(np.mean(positive_dist))
    if not np.isfinite(avg_thickness):
        return target_edge_u8
    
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
        kernel_size = max(1, int(round(avg_thickness)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        target_edge_u8 = cv2.dilate(target_edge_u8, kernel, iterations=1)
    
    return target_edge_u8

# ---------- parser ----------
def _parse_corrupt_args(corrupt_type):
    """
    支持以下形式：
      dogm_seg
      dogm_seg:ms=0.3,0.8|0.5,1.2;match_thick=1;overlay=max
    
    参数:
      - ms: dogm的sigma范围
      - match_thick: 是否匹配边缘粗细（1=是，0=否）
      - overlay: 叠加方式 ('max', 'add', 'or')
      - edge_weight: 分割边缘的权重（0-1）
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
    
    return cfg

# ---------- builder ----------
def build_dogm_seg(opt, log, corrupt_type):
    """
    构建dogm_seg corruption方法
    需要同时接收clean image和segmentation map
    """
    cfg = _parse_corrupt_args(corrupt_type)
    log.info(f"[dogm_seg] ms={cfg['ms']} thin={cfg['thin']}")
    log.info(f"[dogm_seg] match_thick={cfg['match_thick']} overlay={cfg['overlay']} edge_weight={cfg['edge_weight']}")
    log.info(f"[dogm_seg] 使用分割图mask消除血管区域的DoG边缘，保留背景区域的边缘")

    def method(x1, seg=None, *args, **kwargs):
        """
        x1: torch.FloatTensor, [B,3,H,W], range [-1,1], RGB clean image
        seg: torch.FloatTensor, [B,1,H,W], range [-1,1], segmentation map
             (假设黑色=背景，白色=血管，即黑底白血管格式)
        return x0: same shape/range as x1
        """
        if seg is None:
            raise ValueError("dogm_seg requires segmentation map! Please provide seg parameter.")
        
        device = x1.device
        x1_u8 = _to_u8(x1)                # [B,3,H,W] uint8
        seg_u8 = _to_u8(seg)              # [B,1,H,W] uint8
        
        outs = []
        for b in range(x1_u8.shape[0]):
            # 1. 生成dogm边缘图
            img = np.transpose(x1_u8[b], (1, 2, 0))  # HWC RGB
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            
            dog = _multiscale_dog(gray, cfg["ms"], invert_for_dark=bool(cfg["invert"]))
            dogm_edge = _adaptive_binarize(dog, cfg["block"], cfg["C"])
            dogm_edge = _postprocess(dogm_edge, cfg["post_open"], cfg["post_close"])
            
            # 可选：细化dogm边缘
            if cfg["thin"] is not None:
                dogm_edge = _thin_edges(dogm_edge, cfg["thin"])
            
            # 2. 使用分割图mask保留背景区域的DoG纹理
            seg_img = seg_u8[b, 0]  # HW, single channel
            # seg是黑底白血管格式（背景=0，血管=255）
            # 创建背景mask（背景区域=255，血管区域=0）
            background_mask = 255 - seg_img  # 反转：背景=255，血管=0

            # 保留背景区域的dogm边缘，消除血管区域的边缘
            dogm_edge_masked = cv2.bitwise_and(dogm_edge, background_mask)
            
            # 3. 从分割图提取血管边缘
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
            
            # 转换为3通道
            out3 = np.stack([combined, combined, combined], axis=2)  # HWC
            outs.append(np.transpose(out3, (2, 0, 1)))  # CHW
        
        x0_u8 = np.stack(outs, 0)  # B,C,H,W uint8
        x0 = _from_u8(x0_u8, device)  # [-1,1]
        return x0

    return method





