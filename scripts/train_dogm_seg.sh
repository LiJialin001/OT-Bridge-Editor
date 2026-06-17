#!/bin/bash
# ---------------------------------------------------------------
# 训练脚本：使用dogm_seg corruption + vanilla UNet
# ---------------------------------------------------------------

# 设置基本参数
DATASET_DIR="/mnt/CAG_Dataset/datasets/CAG_10K_512"
# SEG_DIR 现在是可选的，会自动检测 dataset-dir 下的 train_annotations 和 val_annotations
# 如果需要手动指定，可以取消下面这行的注释：
# SEG_DIR="/path/to/custom/seg/dir"
LOG_DIR=".log"
NAME="vessel_dogm_seg_vanilla"

# 训练参数
BATCH_SIZE=32
MICROBATCH=4
IMAGE_SIZE=256
NUM_ITR=100000

# corruption参数
# 可选配置示例：
# - dogm_seg (默认配置)
# - dogm_seg:ms=0.3,0.8|0.5,1.2;match_thick=1;overlay=max
# - dogm_seg:ms=0.2,0.5|0.4,0.8;thin=skeleton;overlay=add;edge_weight=0.8
CORRUPT="dogm_seg"

# 执行训练
# 注意：--seg-dir 参数是可选的
# 如果不指定，会自动从 dataset-dir 中查找 train_annotations 和 val_annotations
python train_vanilla.py \
    --name ${NAME} \
    --corrupt ${CORRUPT} \
    --dataset-dir ${DATASET_DIR} \
    --invert-seg \
    --image-size ${IMAGE_SIZE} \
    --batch-size ${BATCH_SIZE} \
    --microbatch ${MICROBATCH} \
    --num-itr ${NUM_ITR} \
    --lr 5e-5 \
    --lr-gamma 0.99 \
    --lr-step 1000 \
    --ema 0.99 \
    --t0 1e-4 \
    --T 1.0 \
    --interval 1000 \
    --beta-max 0.3 \
    --cond-x1 \
    --clip-denoise \
    --log-dir ${LOG_DIR} \
    --log-writer tensorboard \
    --gpu 0

# 参数说明：
# --corrupt dogm_seg: 使用dogm+分割边缘叠加的退化方法
# --invert-seg: 反转分割图（黑底白血管 -> 白底黑血管）
# --cond-x1: 使用退化图像作为条件输入
# --clip-denoise: 在每次去噪时clip到[-1,1]
#
# 如果需要手动指定分割图目录，添加以下参数：
# --seg-dir /path/to/custom/seg/dir \

# 高级配置示例：
# 1. 使用更细的边缘：
#    --corrupt "dogm_seg:ms=0.2,0.5|0.4,0.8;thin=skeleton;overlay=max"
#
# 2. 调整边缘权重：
#    --corrupt "dogm_seg:overlay=add;edge_weight=0.7"
#
# 3. 不匹配边缘粗细：
#    --corrupt "dogm_seg:match_thick=0"


