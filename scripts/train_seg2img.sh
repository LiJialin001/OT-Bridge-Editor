#!/bin/bash

# 训练从分割图到真实图像的I2SB模型
# 使用分割图替代dogms边缘图

# 配置GPU
N_GPU=2
CUDA_DEVICES="0,1"

# 数据集路径（使用512x512数据集，包含分割图）
DATASET_DIR="/mnt/CAG_Dataset/datasets/CAG_10K_512"

# 实验名称
EXP_NAME="seg2img_512"

# 日志目录
LOG_DIR="/mnt/CAG_Dataset/projects/ljl/CoroEdit/I2SB/logs/logs_seg2img_512"

# 训练参数
BATCH_SIZE=4
MICROBATCH=1
IMAGE_SIZE=512
NUM_ITR=500000
LR=1e-4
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

# 检查数据集是否存在
if [ ! -d "$DATASET_DIR/train" ]; then
    echo "Error: 训练数据集不存在: $DATASET_DIR/train"
    exit 1
fi

if [ ! -d "$DATASET_DIR/train_annotations" ]; then
    echo "Error: 分割图目录不存在: $DATASET_DIR/train_annotations"
    exit 1
fi

echo "数据集检查通过，开始训练..."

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

