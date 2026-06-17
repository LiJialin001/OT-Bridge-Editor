# ---------------------------------------------------------------
# DoG-multiscale structure prior as a "corruption" for I2SB
# x1: clean/target image in [-1,1], BCHW, RGB
# return: x0 in [-1,1], BCHW, RGB  (3通道条件，单通道也可在此改成1)
# ---------------------------------------------------------------
import re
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

# ---------- image ops ----------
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

def _percentile_binarize(img_u8, q=0.60):
    t = np.quantile(img_u8.reshape(-1), q)  # q低→保留更多背景
    return (img_u8 >= t).astype(np.uint8) * 255

def _postprocess(binary, open_ksize=3, close_ksize=3):
    out = binary
    if open_ksize > 0:
        k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k1, iterations=1)
    if close_ksize > 0:
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k2, iterations=1)
    return out

def _canny_edge(gray_u8, low_thresh=50, high_thresh=150):
    """使用Canny算法检测细边缘"""
    edges = cv2.Canny(gray_u8, low_thresh, high_thresh)
    return edges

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

def _fine_dog(gray_u8, sigma_pairs, invert_for_dark=True):
    """使用更小的sigma生成更细的DoG边缘"""
    x = gray_u8.astype(np.float32)
    if invert_for_dark:
        x = 255.0 - x
    acc = None
    for s1, s2 in sigma_pairs:
        g1 = cv2.GaussianBlur(x, (0, 0), s1)
        g2 = cv2.GaussianBlur(x, (0, 0), s2)
        dog = np.maximum(g1 - g2, 0.0)
        acc = dog if acc is None else np.maximum(acc, dog)
    # 增强对比度以获得更清晰的边缘
    acc = cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return acc

# ---------- parser ----------
def _parse_corrupt_args(corrupt_type):
    """
    支持以下形式（全可选）：
      dogms
      dogms:mode=canny;low=30;high=100;thin=skeleton
      dogms:mode=fine_dog;ms=0.3,0.7|0.5,1.0;thin=skeleton;post=1,1
    
    mode选项:
      - 'canny': Canny边缘检测（细边缘）
      - 'fine_dog': 精细DoG（使用更小的sigma）
      - 'adapt': 自适应阈值DoG（默认，较粗）
      - 'percentile': 百分位阈值DoG（较粗）
      - 'raw': 原始DoG强度图
    
    thin选项: 'skeleton'（骨架化）或 'morph'（形态学）或 None（不细化）
    """
    # 默认参数 - 敏感配置，能捕捉骨骼等低对比度边缘
    cfg = dict(
        mode="adapt",           # 'canny' | 'fine_dog' | 'adapt' | 'percentile' | 'raw'
        ms=[(0.3,0.8),(0.5,1.2),(0.8,2.0)],  # 敏感的sigma范围
        block=35, C=-8, q=0.60,  # C=-8 更敏感的阈值
        post_open=1, post_close=1,  # 小的形态学核
        invert=1,
        thin='skeleton',        # 'skeleton' | 'morph' | None
        canny_low=30,          # Canny低阈值
        canny_high=100,        # Canny高阈值
    )
    if ":" not in corrupt_type:
        return cfg
    _, argstr = corrupt_type.split(":", 1)
    for kv in argstr.split(";"):
        if not kv.strip():
            continue
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        k = k.strip().lower()
        v = v.strip()
        if k == "mode":
            cfg["mode"] = v
        elif k == "ms":
            # "a,b|c,d|e,f" -> [(a,b),(c,d),(e,f)]
            pairs = []
            for token in v.split("|"):
                a, b = token.split(",")
                pairs.append((float(a), float(b)))
            cfg["ms"] = pairs
        elif k == "block":
            cfg["block"] = int(v)
        elif k == "c":
            cfg["C"] = int(v)
        elif k == "q":
            cfg["q"] = float(v)
        elif k == "post":
            a, b = v.split(",")
            cfg["post_open"] = int(a)
            cfg["post_close"] = int(b)
        elif k == "invert":
            cfg["invert"] = int(v)
        elif k == "thin":
            cfg["thin"] = None if v.lower() == "none" else v
        elif k == "low":
            cfg["canny_low"] = int(v)
        elif k == "high":
            cfg["canny_high"] = int(v)
    return cfg

# ---------- builder ----------
def build_dogms(opt, log, corrupt_type):
    cfg = _parse_corrupt_args(corrupt_type)
    log.info(f"[dogms] mode={cfg['mode']} thin={cfg['thin']}")
    if cfg['mode'] in ['fine_dog', 'adapt', 'percentile']:
        log.info(f"[dogms] ms={cfg['ms']} post=({cfg['post_open']},{cfg['post_close']}) invert={cfg['invert']}")
    if cfg['mode'] == 'canny':
        log.info(f"[dogms] canny_low={cfg['canny_low']} canny_high={cfg['canny_high']}")

    def method(x1, *args, **kwargs):
        """
        x1: torch.FloatTensor, [B,3,H,W], range [-1,1], RGB
        return x0: same shape/range
        """
        device = x1.device
        x1_u8 = _to_u8(x1)                # [B,3,H,W] uint8
        outs = []
        for b in range(x1_u8.shape[0]):
            img = np.transpose(x1_u8[b], (1,2,0))                   # HWC
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            
            # 根据mode选择边缘检测方法
            if cfg["mode"] == "canny":
                # Canny边缘检测（细边缘）
                out = _canny_edge(gray, cfg["canny_low"], cfg["canny_high"])
            elif cfg["mode"] == "fine_dog":
                # 精细DoG
                dog = _fine_dog(gray, cfg["ms"], invert_for_dark=bool(cfg["invert"]))
                binm = _adaptive_binarize(dog, cfg["block"], cfg["C"])
                binm = _postprocess(binm, cfg["post_open"], cfg["post_close"])
                out = binm
            elif cfg["mode"] == "adapt":
                # 自适应阈值DoG（原方法）
                dog  = _multiscale_dog(gray, cfg["ms"], invert_for_dark=bool(cfg["invert"]))
                binm = _adaptive_binarize(dog, cfg["block"], cfg["C"])
                binm = _postprocess(binm, cfg["post_open"], cfg["post_close"])
                out = binm
            elif cfg["mode"] == "percentile":
                # 百分位阈值DoG
                dog  = _multiscale_dog(gray, cfg["ms"], invert_for_dark=bool(cfg["invert"]))
                binm = _percentile_binarize(dog, cfg["q"])
                binm = _postprocess(binm, cfg["post_open"], cfg["post_close"])
                out = binm
            else:
                # raw DoG 强度图
                dog  = _multiscale_dog(gray, cfg["ms"], invert_for_dark=bool(cfg["invert"]))
                out = dog
            
            # 可选：细化边缘
            if cfg["thin"] is not None:
                out = _thin_edges(out, cfg["thin"])

            # 回到 3 通道，便于与现有网络兼容
            out3 = np.stack([out, out, out], axis=2)                # HWC
            outs.append(np.transpose(out3, (2,0,1)))                # CHW

        x0_u8 = np.stack(outs, 0)                                   # B,C,H,W uint8
        x0 = _from_u8(x0_u8, device)                                # [-1,1]
        return x0

    return method


# ---------- 测试代码 ----------
if __name__ == "__main__":
    import os
    from PIL import Image
    import argparse
    
    parser = argparse.ArgumentParser(description='测试边缘检测效果')
    parser.add_argument('--input', type=str, required=True, help='输入图像路径')
    parser.add_argument('--output-dir', type=str, default='./edge_test_results', help='输出目录')
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 读取图像
    img_path = args.input
    img = Image.open(img_path).convert('RGB')
    img_array = np.array(img)
    
    # 转换为torch tensor [-1,1]
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float()  # CHW
    img_tensor = img_tensor / 127.5 - 1.0  # 归一化到[-1,1]
    img_tensor = img_tensor.unsqueeze(0)  # BCHW
    
    # 测试不同的边缘检测方法
    test_configs = [
        ('canny_fine', 'dogms:mode=canny;low=30;high=100;thin=skeleton'),
        ('canny_default', 'dogms:mode=canny;low=50;high=150;thin=none'),
        ('fine_dog_skeleton', 'dogms:mode=fine_dog;ms=0.3,0.7|0.5,1.0;thin=skeleton;post=1,1'),
        ('fine_dog', 'dogms:mode=fine_dog;ms=0.3,0.7|0.5,1.0;thin=none;post=1,1'),
        ('fine_dog_smaller', 'dogms:mode=fine_dog;ms=0.2,0.5|0.4,0.8;thin=skeleton;post=0,0'),
        ('original_coarse', 'dogms:mode=adapt;ms=0.6,1.4|0.8,2.0|1.2,3.0|1.6,4.0;post=3,3;thin=none'),
    ]
    
    print(f"\n正在处理图像: {img_path}")
    print(f"图像尺寸: {img.size}")
    print(f"输出目录: {args.output_dir}\n")
    
    # 创建一个简单的log类
    class SimpleLog:
        def info(self, msg):
            print(msg)
    
    log = SimpleLog()
    
    # 测试每个配置
    for name, config in test_configs:
        print(f"生成 {name}...")
        method = build_dogms(None, log, config)
        
        with torch.no_grad():
            edge_tensor = method(img_tensor)
        
        # 转换回图像
        edge_array = _to_u8(edge_tensor[0])  # CHW
        edge_img = Image.fromarray(np.transpose(edge_array, (1, 2, 0)))
        
        # 保存
        output_path = os.path.join(args.output_dir, f'{name}.png')
        edge_img.save(output_path)
        print(f"  保存到: {output_path}")
    
    # 保存原图用于对比
    original_path = os.path.join(args.output_dir, 'original.png')
    img.save(original_path)
    print(f"\n原图保存到: {original_path}")
    
    print("\n✓ 所有测试完成!")
    print(f"\n可以查看 {args.output_dir} 目录下的结果图像")
    print("\n推荐配置:")
    print("  - 最细边缘: dogms:mode=canny;low=30;high=100;thin=skeleton")
    print("  - 平衡效果: dogms:mode=fine_dog;ms=0.3,0.7|0.5,1.0;thin=skeleton;post=1,1")
    print("  - 更细DoG: dogms:mode=fine_dog;ms=0.2,0.5|0.4,0.8;thin=skeleton;post=0,0")