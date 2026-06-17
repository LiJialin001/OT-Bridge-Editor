# ---------------------------------------------------------------
# Segmentation-to-Image: 从分割图到真实图像的I2SB训练
# 用分割图替代dogms边缘图作为x0的退化
# ---------------------------------------------------------------

import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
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

def _construct_seg_path(img_path, seg_base_dir):
    """
    从图像路径构造分割图路径
    
    img_path例子: /path/to/train/0/CAG_train_000001.jpg
    返回: /path/to/train_annotations/0/CAG_train_000001.png
    """
    img_path = Path(img_path)
    
    # 获取文件名并替换扩展名
    base_name = img_path.stem  # CAG_train_000001
    seg_filename = base_name + '.png'
    
    # 获取类别文件夹（如果有的话）
    parent_dir = img_path.parent.name  # 0
    
    # 如果seg_base_dir是相对路径，则相对于图像父目录
    if not os.path.isabs(seg_base_dir):
        # 从 train/0 找到 train_annotations/0
        dataset_root = img_path.parent.parent  # /path/to/train -> /path/to
        seg_base_path = dataset_root / seg_base_dir
    else:
        seg_base_path = Path(seg_base_dir)
    
    # 构造完整的分割图路径
    seg_path = seg_base_path / parent_dir / seg_filename
    
    return seg_path

def _load_segmentation_image(seg_path, image_size, device):
    """
    加载分割图并转换为tensor
    
    Args:
        seg_path: 分割图路径
        image_size: 目标图像尺寸
        device: torch设备
    
    Returns:
        tensor: [1, H, W] in range [-1, 1]
    """
    if not os.path.exists(seg_path):
        print(f"Warning: Segmentation not found: {seg_path}, returning black image")
        return torch.zeros(1, image_size, image_size, device=device) - 1.0  # 全黑 = -1
    
    # 加载分割图（灰度图）
    seg = Image.open(seg_path).convert('L')
    
    # Resize到目标尺寸
    if seg.size != (image_size, image_size):
        seg = seg.resize((image_size, image_size), Image.NEAREST)
    
    seg_array = np.array(seg)
    
    # 转换为tensor [H, W] -> [1, H, W]
    seg_tensor = torch.from_numpy(seg_array).unsqueeze(0).float()
    
    # 归一化到[-1, 1]
    seg_tensor = seg_tensor / 127.5 - 1.0
    
    return seg_tensor.to(device)

# ---------- parser ----------
def _parse_corrupt_args(corrupt_type):
    """
    解析corruption参数
    支持格式:
      segmentation
      segmentation:dir=train_annotations
      segmentation:dir=train_annotations;channels=3
    
    Args:
        dir: 分割图目录相对路径 (默认: train_annotations 或 val_annotations)
        channels: 输出通道数 (默认: 3, 可选: 1)
    """
    cfg = dict(
        seg_dir=None,  # 自动推断
        channels=3,    # 3通道RGB格式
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
        
        if k == "dir":
            cfg["seg_dir"] = v
        elif k == "channels":
            cfg["channels"] = int(v)
    
    return cfg

# ---------- builder ----------
def build_segmentation(opt, log, corrupt_type):
    """
    构建分割图加载器（用于从分割图到真实图像的训练）
    
    这个方法从磁盘加载预先生成的分割图，而不是从真实图像生成边缘图。
    分割图将作为x0（起始点），真实图像作为x1（终点）。
    
    注意：需要配合SegmentationLMDBWrapper使用，该wrapper会加载分割图。
    """
    cfg = _parse_corrupt_args(corrupt_type)
    log.info(f"[Segmentation] Building segmentation corruption (seg->real)...")
    log.info(f"[Segmentation] channels={cfg['channels']}")
    log.info(f"[Segmentation] This method requires dataset to provide segmentation maps")
    
    def method(x1, seg=None, **kwargs):
        """
        x1: torch.FloatTensor, [B,3,H,W], range [-1,1], RGB真实图像
        seg: torch.FloatTensor, [B,1,H,W] or [B,3,H,W], range [-1,1], 分割图（从dataset加载）
        return x0: 分割图, same shape/device as x1
        
        在这个训练模式下：
        - x0 = segmentation map (起始点)
        - x1 = real image (终点)
        - 训练目标：从分割图生成真实图像
        """
        device = x1.device
        B, C, H, W = x1.shape
        
        if seg is None:
            raise ValueError(
                "Segmentation corruption requires 'seg' argument from dataset. "
                "Please wrap your dataset with SegmentationLMDBWrapper."
            )
        
        # 确保seg在正确的设备上
        if seg.device != device:
            seg = seg.to(device)
        
        # 如果分割图是单通道，但需要3通道输出
        if seg.shape[1] == 1 and cfg["channels"] == 3:
            seg = seg.repeat(1, 3, 1, 1)  # [B, 1, H, W] -> [B, 3, H, W]
        elif seg.shape[1] == 3 and cfg["channels"] == 1:
            # 如果分割图是3通道，但只需要1通道，取平均
            seg = seg.mean(dim=1, keepdim=True)  # [B, 3, H, W] -> [B, 1, H, W]
        
        # 确保shape匹配
        if seg.shape[2:] != (H, W):
            seg = F.interpolate(seg, size=(H, W), mode='nearest')
        
        return seg
    
    return method

# ---------- 测试代码 ----------
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='测试分割图加载')
    parser.add_argument('--img-path', type=str, required=True, help='输入图像路径')
    parser.add_argument('--seg-dir', type=str, default='train_annotations', help='分割图目录')
    args = parser.parse_args()
    
    # 构造分割图路径
    seg_path = _construct_seg_path(args.img_path, args.seg_dir)
    print(f"图像路径: {args.img_path}")
    print(f"分割图路径: {seg_path}")
    print(f"分割图存在: {os.path.exists(seg_path)}")
    
    if os.path.exists(seg_path):
        # 加载并显示
        seg_tensor = _load_segmentation_image(seg_path, 512, 'cpu')
        print(f"分割图shape: {seg_tensor.shape}")
        print(f"分割图范围: [{seg_tensor.min():.2f}, {seg_tensor.max():.2f}]")
        
        # 保存预览
        seg_u8 = _to_u8(seg_tensor)
        seg_img = Image.fromarray(seg_u8[0], mode='L')
        output_path = 'seg_preview.png'
        seg_img.save(output_path)
        print(f"预览已保存到: {output_path}")

