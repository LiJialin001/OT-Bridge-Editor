# ---------------------------------------------------------------
# Edge-to-Image: 从边缘图到真实图像的I2SB训练
# 用边缘图替代其他退化方式作为x0的起点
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

def _construct_edge_path(img_path, edge_base_dir):
    """
    从图像路径构造边缘图路径
    
    img_path例子: /path/to/train/0/CAG_train_000001.jpg
    返回: /path/to/train_annotations/0/CAG_train_000001.png
    """
    img_path = Path(img_path)
    
    # 获取文件名并替换扩展名
    base_name = img_path.stem  # CAG_train_000001
    edge_filename = base_name + '.png'
    
    # 获取类别文件夹（如果有的话）
    parent_dir = img_path.parent.name  # 0
    
    # 如果edge_base_dir是相对路径，则相对于图像父目录
    if not os.path.isabs(edge_base_dir):
        # 从 train/0 找到 train_annotations/0
        dataset_root = img_path.parent.parent  # /path/to/train -> /path/to
        edge_base_path = dataset_root / edge_base_dir
    else:
        edge_base_path = Path(edge_base_dir)
    
    # 构造完整的边缘图路径
    edge_path = edge_base_path / parent_dir / edge_filename
    
    return edge_path

def _load_edge_image(edge_path, image_size, device):
    """
    加载边缘图并转换为tensor
    
    Args:
        edge_path: 边缘图路径
        image_size: 目标图像尺寸
        device: torch设备
    
    Returns:
        tensor: [1, H, W] in range [-1, 1]
    """
    if not os.path.exists(edge_path):
        print(f"Warning: Edge map not found: {edge_path}, returning black image")
        return torch.zeros(1, image_size, image_size, device=device) - 1.0  # 全黑 = -1
    
    # 加载边缘图（灰度图）
    edge = Image.open(edge_path).convert('L')
    
    # Resize到目标尺寸
    if edge.size != (image_size, image_size):
        edge = edge.resize((image_size, image_size), Image.NEAREST)
    
    edge_array = np.array(edge)
    
    # 转换为tensor [H, W] -> [1, H, W]
    edge_tensor = torch.from_numpy(edge_array).unsqueeze(0).float()
    
    # 归一化到[-1, 1]
    edge_tensor = edge_tensor / 127.5 - 1.0
    
    return edge_tensor.to(device)

# ---------- parser ----------
def _parse_corrupt_args(corrupt_type):
    """
    解析corruption参数
    支持格式:
      edge
      edge:dir=train_annotations
      edge:dir=train_annotations;channels=3
    
    Args:
        dir: 边缘图目录相对路径 (默认: train_annotations 或 val_annotations)
        channels: 输出通道数 (默认: 3, 可选: 1)
    """
    cfg = dict(
        edge_dir=None,  # 自动推断
        channels=3,     # 3通道RGB格式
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
            cfg["edge_dir"] = v
        elif k == "channels":
            cfg["channels"] = int(v)
    
    return cfg

# ---------- builder ----------
def build_edge(opt, log, corrupt_type, edge_channels=3):
    """
    构建边缘图加载器（用于从边缘图到真实图像的训练）
    
    这个方法从磁盘加载预先生成的边缘图，作为薛定谔桥的起点。
    边缘图将作为x0（起始点），真实图像作为x1（终点）。
    
    注意：需要配合SegmentationLMDBWrapper使用，该wrapper会加载边缘图。
    """
    cfg = _parse_corrupt_args(corrupt_type)
    cfg["channels"] = edge_channels  # 使用命令行参数
    
    log.info(f"[Edge] Building edge corruption (edge->real)...")
    log.info(f"[Edge] channels={cfg['channels']}")
    log.info(f"[Edge] This method requires dataset to provide edge maps")
    
    def method(x1, seg=None, **kwargs):
        """
        x1: torch.FloatTensor, [B,3,H,W], range [-1,1], RGB真实图像
        seg: torch.FloatTensor, [B,1,H,W] or [B,3,H,W], range [-1,1], 边缘图（从dataset加载）
        return x0: 边缘图, same shape/device as x1
        
        在这个训练模式下：
        - x0 = edge map (起始点)
        - x1 = real image (终点)
        - 训练目标：从边缘图生成真实图像
        
        注意：这里复用了seg参数名，因为SegmentationLMDBWrapper返回的第二个元素就是seg
        但在edge2img的context下，它实际上是edge map
        """
        device = x1.device
        B, C, H, W = x1.shape
        
        if seg is None:
            raise ValueError(
                "Edge corruption requires 'seg' argument from dataset. "
                "Please wrap your dataset with SegmentationLMDBWrapper."
            )
        
        # 确保edge在正确的设备上
        edge = seg
        if edge.device != device:
            edge = edge.to(device)
        
        # 如果边缘图是单通道，但需要3通道输出
        if edge.shape[1] == 1 and cfg["channels"] == 3:
            edge = edge.repeat(1, 3, 1, 1)  # [B, 1, H, W] -> [B, 3, H, W]
        elif edge.shape[1] == 3 and cfg["channels"] == 1:
            # 如果边缘图是3通道，但只需要1通道，取平均
            edge = edge.mean(dim=1, keepdim=True)  # [B, 3, H, W] -> [B, 1, H, W]
        
        # 确保shape匹配
        if edge.shape[2:] != (H, W):
            edge = F.interpolate(edge, size=(H, W), mode='nearest')
        
        return edge
    
    return method

# ---------- 测试代码 ----------
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='测试边缘图加载')
    parser.add_argument('--img-path', type=str, required=True, help='输入图像路径')
    parser.add_argument('--edge-dir', type=str, default='train_annotations', help='边缘图目录')
    args = parser.parse_args()
    
    # 构造边缘图路径
    edge_path = _construct_edge_path(args.img_path, args.edge_dir)
    print(f"图像路径: {args.img_path}")
    print(f"边缘图路径: {edge_path}")
    print(f"边缘图存在: {os.path.exists(edge_path)}")
    
    if os.path.exists(edge_path):
        # 加载并显示
        edge_tensor = _load_edge_image(edge_path, 512, 'cpu')
        print(f"边缘图shape: {edge_tensor.shape}")
        print(f"边缘图范围: [{edge_tensor.min():.2f}, {edge_tensor.max():.2f}]")
        
        # 保存预览
        edge_u8 = _to_u8(edge_tensor)
        edge_img = Image.fromarray(edge_u8[0], mode='L')
        output_path = 'edge_preview.png'
        edge_img.save(output_path)
        print(f"预览已保存到: {output_path}")

