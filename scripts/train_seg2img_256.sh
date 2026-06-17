#!/bin/bash

# 训练从分割图到真实图像的I2SB模型（256x256版本）
# 使用分割图替代dogms边缘图

# 配置GPU
N_GPU=2
CUDA_DEVICES="0,1"

# 数据集路径
DATASET_DIR="/mnt/CAG_Dataset/datasets/CAG_10K_256"

# 实验名称
EXP_NAME="seg2img_256"

# 日志目录
LOG_DIR="/mnt/CAG_Dataset/projects/ljl/CoroEdit/I2SB/logs/logs_seg2img_256"

# 训练参数
BATCH_SIZE=16
MICROBATCH=4
IMAGE_SIZE=256
NUM_ITR=500000
LR=5e-5
BETA_MAX=10

echo "======================================"
echo "训练配置："
echo "  实验名称: $EXP_NAME"
echo "  数据集: $DATASET_DIR"
echo "  图像尺寸: ${IMAGE_SIZE}x${IMAGE_SIZE}"
echo "  Batch Size: $BATCH_SIZE"
echo "  GPU数量: $N_GPU"
echo "  训练迭代数: $NUM_ITR"
echo "======================================"

# 注意：CAG_10K_256可能没有分割图，需要先生成
# 可以使用convert_annotations脚本从512版本转换

echo "开始训练..."

# 运行训练
CUDA_VISIBLE_DEVICES=$CUDA_DEVICES python train.py \
    --name $EXP_NAME \
    --n-gpu-per-node $N_GPU \
    --corrupt segmentation \
    --cond-x1 \
    --invert-seg \
    --image-size $IMAGE_SIZE \
    --dataset-dir $DATASET_DIR \
    --batch-size $BATCH_SIZE \
    --microbatch $MICROBATCH \
    --num-itr $NUM_ITR \
    --lr $LR \
    --log-writer tensorboard \
    --beta-max $BETA_MAX \
    --log-dir $LOG_DIR

echo ""
echo "注意: 使用 --invert-seg 将黑底白血管转换为白底黑血管"
echo "      这样血管(暗)=-1，背景(亮)=+1，与X光成像物理特性一致"

echo "训练完成！"
echo "模型保存在: ./results/$EXP_NAME/"
echo "日志保存在: $LOG_DIR"

