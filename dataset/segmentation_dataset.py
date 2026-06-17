import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch.nn.functional as F

SUPPORTED_SEG_EXTS = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')

def _build_seg_candidates(img_path):
    """Return possible segmentation filenames from an image path stem."""
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    return [base_name + ext for ext in SUPPORTED_SEG_EXTS]

class SegmentationWrapper(Dataset):
    """
    包装现有ImageNet数据集，添加分割图加载功能
    """
    def __init__(self, base_dataset, seg_dir, num_classes=150, normalize=True, image_size=256):
        """
        Args:
            base_dataset: 基础ImageNet数据集
            seg_dir: 分割图目录路径
            num_classes: 分割类别数（如ADE20K为150类）
            normalize: 是否将分割图归一化到[-1,1]
            image_size: 图像尺寸 (256, 512, etc.)
        """
        self.base_dataset = base_dataset
        self.seg_dir = seg_dir
        self.num_classes = num_classes
        self.normalize = normalize
        self.image_size = image_size
        
    def __len__(self):
        return len(self.base_dataset)
    
    def _load_segmentation(self, img_path):
        """
        加载分割图
        支持从train/val目录结构自动找到对应的train_annotations/val_annotations目录
        """
        if self.seg_dir is None:
            # 返回全0分割图
            return torch.zeros(1, self.image_size, self.image_size)
        
        # 获取类别文件夹（如果是ImageNet格式的话）
        # 例如: /path/to/train/0/CAG_train_000001.jpg -> 0
        parent_dir = os.path.basename(os.path.dirname(img_path))
        seg_candidates = _build_seg_candidates(img_path)
        tried_paths = []
        seg_path = None

        # 优先在 seg_dir/parent_dir 下查找
        for seg_name in seg_candidates:
            cand = os.path.join(self.seg_dir, parent_dir, seg_name)
            tried_paths.append(cand)
            if os.path.exists(cand):
                seg_path = cand
                break

        # 其次在 seg_dir 根目录查找
        if seg_path is None:
            for seg_name in seg_candidates:
                cand = os.path.join(self.seg_dir, seg_name)
                tried_paths.append(cand)
                if os.path.exists(cand):
                    seg_path = cand
                    break

        if seg_path is None:
            # 如果分割图不存在，返回全0分割图
            print(f"Warning: Segmentation not found. Tried: {tried_paths[:4]} ...")
            return torch.zeros(1, self.image_size, self.image_size)
        
        # 加载分割图（假设为单通道灰度图，像素值0-255）
        seg = Image.open(seg_path).convert('L')  # 确保是灰度图
        
        # Resize到目标尺寸
        if seg.size != (self.image_size, self.image_size):
            seg = seg.resize((self.image_size, self.image_size), Image.NEAREST)
        
        seg = np.array(seg)
        
        # 转换为tensor [1, H, W]
        seg = torch.from_numpy(seg).unsqueeze(0).float()
        
        # 归一化到[-1, 1]
        if self.normalize:
            # 假设原始值在0-255范围
            seg = (seg / 255.0) * 2 - 1
        
        return seg
    
    def __getitem__(self, index):
        img, label = self.base_dataset[index]
        
        # 获取图像路径（需要访问dataset的内部结构）
        img_path = self.base_dataset.samples[index][0]
        seg = self._load_segmentation(img_path)
        
        return img, seg, label


class SegmentationLMDBWrapper(Dataset):
    """
    为LMDB数据集添加分割图支持
    从图像路径自动推断分割图路径
    """
    def __init__(self, lmdb_dataset, seg_dir=None, num_classes=150, image_size=256, invert_seg=True):
        """
        Args:
            lmdb_dataset: LMDB ImageNet数据集
            seg_dir: 分割图存储目录（如果为None则自动推断）
            num_classes: 分割类别数（用于归一化）
            image_size: 图像尺寸
            invert_seg: 是否反转分割图（True=反转黑底白血管为白底黑血管）
        """
        self.lmdb_dataset = lmdb_dataset
        self.seg_dir = seg_dir
        self.num_classes = num_classes
        self.image_size = image_size
        self.invert_seg = invert_seg
        
        # 如果没有指定seg_dir，尝试自动推断
        if self.seg_dir is None and hasattr(lmdb_dataset, 'samples') and len(lmdb_dataset.samples) > 0:
            # 从第一个样本路径推断
            first_path = lmdb_dataset.samples[0][0]
            # 例如: /path/to/train/0/image.jpg -> /path/to/train_annotations
            first_path_obj = os.path.dirname(os.path.dirname(first_path))  # /path/to/train
            base_name = os.path.basename(first_path_obj)  # train 或 val
            dataset_root = os.path.dirname(first_path_obj)  # /path/to
            self.seg_dir = os.path.join(dataset_root, f"{base_name}_annotations")
            print(f"[SegmentationLMDBWrapper] Auto-inferred seg_dir: {self.seg_dir}")
    
    def __len__(self):
        return len(self.lmdb_dataset)
    
    def _load_segmentation(self, img_path):
        """
        从图像路径加载对应的分割图
        img_path: /path/to/train/0/CAG_train_000001.jpg
        返回: /path/to/train_annotations/0/CAG_train_000001.png
        """
        if self.seg_dir is None or not os.path.exists(self.seg_dir):
            # 返回全0分割图
            print(f"Warning: seg_dir not found: {self.seg_dir}")
            return torch.zeros(1, self.image_size, self.image_size)
        
        # 获取类别文件夹
        parent_dir = os.path.basename(os.path.dirname(img_path))  # 0

        seg_candidates = _build_seg_candidates(img_path)
        tried_paths = []
        seg_path = None

        # 优先在 seg_dir/parent_dir 下查找
        for seg_name in seg_candidates:
            cand = os.path.join(self.seg_dir, parent_dir, seg_name)
            tried_paths.append(cand)
            if os.path.exists(cand):
                seg_path = cand
                break

        # 其次在 seg_dir 根目录查找
        if seg_path is None:
            for seg_name in seg_candidates:
                cand = os.path.join(self.seg_dir, seg_name)
                tried_paths.append(cand)
                if os.path.exists(cand):
                    seg_path = cand
                    break

        if seg_path is None:
            # 如果找不到分割图，返回全0
            print(f"Warning: Segmentation not found. Tried: {tried_paths[:4]} ...")
            return torch.zeros(1, self.image_size, self.image_size)
        
        # 加载分割图
        seg = Image.open(seg_path)
        
        # Resize到目标尺寸
        if seg.size != (self.image_size, self.image_size):
            seg = seg.resize((self.image_size, self.image_size), Image.NEAREST)
        
        seg = np.array(seg)
        
        # 反转分割图：黑底白血管 → 白底黑血管
        # 这样血管(暗)=-1，背景(亮)=+1，与真实X光图像语义一致
        if self.invert_seg:
            seg = 255 - seg
        
        # 转换为tensor
        if len(seg.shape) == 2:
            seg = torch.from_numpy(seg).long()
            seg = seg.unsqueeze(0).float()
        else:
            seg = torch.from_numpy(seg).permute(2, 0, 1).float()
            # 如果是多通道，取第一个通道
            if seg.shape[0] > 1:
                seg = seg[0:1, :, :]
        
        # 归一化到[-1, 1]（假设分割图是0-255的灰度图）
        # 反转后：血管(0) → -1, 背景(255) → +1
        seg = seg / 127.5 - 1.0
        
        return seg
    
    def __getitem__(self, index):
        img, label = self.lmdb_dataset[index]
        
        # 获取图像路径（从lmdb_dataset.samples）
        if hasattr(self.lmdb_dataset, 'samples'):
            img_path = self.lmdb_dataset.samples[index][0]
        else:
            # Fallback
            print(f"Warning: Cannot get image path for index {index}")
            return img, torch.zeros(1, self.image_size, self.image_size), label
        
        # 加载对应的分割图
        seg = self._load_segmentation(img_path)
        
        return img, seg, label