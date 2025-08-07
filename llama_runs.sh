#!/bin/bash

# Generate a random port number
randport=$(shuf -i8000-9999 -n1)

# Run the Python script with specified parameters
CUDA_VISIBLE_DEVICES=4,5,6,7 python -u main_llama.py \
      --dist-url "tcp://127.0.0.1:${randport}" --dist-backend 'nccl' \
      --multiprocessing-distributed --world-size 1 --rank 0 \
      --exp-name='test_exp' --image-dir='/home/kty4119/CR/Train/datasets/results/images'  \
      --log-base-dir='/home/kty4119/CR/train_regular/ic_llama_runs/' --dataset-dir='/home/kty4119/CR/Train/datasets/results/image_pairs'\
      --precision='fp16'  --print-freq=100
