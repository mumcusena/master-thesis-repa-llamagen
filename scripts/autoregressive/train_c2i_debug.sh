#!/bin/bash
set -x

export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"

torchrun \
--nnodes=1 --nproc_per_node=1 --node_rank=0 \
--master_addr=127.0.0.1 --master_port=29501 \
autoregressive/train/train_c2i.py \
--gpt-model GPT-B \
--global-batch-size 4 \
--epochs 1 \
--num-workers 2 \
--no-compile \
"$@"
