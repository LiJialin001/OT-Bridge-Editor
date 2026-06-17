#!/bin/bash

# ---------------------------------------------------------------
# Edge-to-Image 训练脚本
# 使用边缘图作为起点，真实图像作为终点
# 边缘图路径: /mnt/CAG_Dataset/datasets/CAG_edge_512/train_annotations/0
# 真实图像路径: /mnt/CAG_Dataset/datasets/CAG_edge_512/train/0
# ---------------------------------------------------------------

# 进入项目目录
cd "$(dirname "$0")/.." || exit

# 数据集配置
DATASET_DIR="/mnt/CAG_Dataset/datasets/CAG_edge_512"
IMAGE_SIZE=512
BATCH_SIZE=16
MICROBATCH=2

# 训练配置
NUM_ITR=1000000
LR=5e-5
INTERVAL=1000
BETA_MAX=0.3

# 实验名称
EXP_NAME="edge2img_512"

# GPU配置
GPU=0

# 边缘图配置
EDGE_CHANNELS=3  # 3通道RGB输出
INVERT_EDGE=""   # 如果需要反转边缘图，添加 --invert-edge

# 日志配置
LOG_DIR=".log/edge2img"

echo "=========================================="
echo "Edge-to-Image Training"
echo "=========================================="
echo "Dataset:      $DATASET_DIR"
echo "Image Size:   $IMAGE_SIZE"
echo "Batch Size:   $BATCH_SIZE"
echo "Microbatch:   $MICROBATCH"
echo "Iterations:   $NUM_ITR"
echo "Learning Rate: $LR"
echo "Experiment:   $EXP_NAME"
echo "GPU:          $GPU"
echo "Edge Channels: $EDGE_CHANNELS"
echo "=========================================="

# 运行训练
python train_edge2img.py \
    --name "$EXP_NAME" \
    --corrupt edge \
    --dataset-dir "$DATASET_DIR" \
    --image-size $IMAGE_SIZE \
    --batch-size $BATCH_SIZE \
    --microbatch $MICROBATCH \
    --num-itr $NUM_ITR \
    --lr $LR \
    --interval $INTERVAL \
    --beta-max $BETA_MAX \
    --gpu $GPU \
    --edge-channels $EDGE_CHANNELS \
    --log-dir "$LOG_DIR" \
    --cond-x1 \
    $INVERT_EDGE \
    "$@"

# 可选参数说明:
# --ckpt <checkpoint_name>  : 从已有检查点恢复训练
# --invert-edge             : 反转边缘图（白底黑边 -> 黑底白边）
# --edge-channels 1         : 使用单通道边缘图输出
# --log-writer wandb        : 使用wandb记录训练日志
# --wandb-api-key <key>     : wandb API密钥
# --wandb-user <username>   : wandb用户名
# --clip-denoise            : 在每一步将预测图像裁剪到[-1,1]
# --ot-ode                  : 使用OT-ODE模型

echo ""
echo "Training completed!"
echo "Results saved to: results/$EXP_NAME"

