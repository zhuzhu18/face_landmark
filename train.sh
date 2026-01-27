#!/usr/bin/env bash

CUDA_VISIBLE_DEVICES=0,1 \
PYTHONPATH="$(dirname $0)":$PYTHONPATH \
python -m torch.distributed.launch \
  --nnodes=1 \
  --nproc_per_node=2 \
  --node_rank=0 \
  --master_port=4321 \
  --master_addr=127.0.0.1 \
  train.py \
  -opt face_landmark/options/train_landmark_with_weight.yml \
  --launcher pytorch \
  --force_yml datasets:train_1:pin_memory=false \
  --auto_resume      # 自动根据training_states中的最大编号的xxx.state来恢复训练
