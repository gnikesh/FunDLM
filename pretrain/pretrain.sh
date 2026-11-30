#!/usr/bin/env bash
# Pre-train FunDLM with the settings of the paper.
#
# All four released models used the same recipe: 240,000 updates of 512 sequences each,
# learning rate 2e-4 (30,000 warm-up updates, then cosine decay), weight decay 1e-5,
# gradient clipping 1.0 and seed 32. These are the defaults of pretrain.py.
#
# "512 sequences per update" is reached as GPUS x BATCH x ACCUMULATE. Choose BATCH as
# large as your GPU memory allows and set ACCUMULATE so that the product stays 512:
#
#   Model           dataset                  layers  GPUs in the paper   BATCH  ACCUMULATE
#   Small-512bp     gnikesh/FunDLM-512bp       24    1 x RTX 4080            8      64
#   Small-1024bp    gnikesh/FunDLM-1024bp      24    1 x B200 (180 GB)      16      32
#   Medium-512bp    gnikesh/FunDLM-512bp       64    8 x A100 (80 GB)        8       8
#   Medium-1024bp   gnikesh/FunDLM-1024bp      64    8 x A100 (80 GB)        8       8
#
# Run from the repository folder:
#   bash pretrain/pretrain.sh

set -euo pipefail

# ---- edit these lines -----------------------------------------------------------------
NAME="FunDLM-Small-1024bp"          # name of the output folder
DATASET="gnikesh/FunDLM-1024bp"     # or gnikesh/FunDLM-512bp, or a folder made by make_dataset.py
SIZE="--n_layer 24 --d_state 64 --expand 2"       # Small
# SIZE="--n_layer 64 --d_state 128 --expand 4"    # Medium
GPUS=1
BATCH=16
ACCUMULATE=32
# ---------------------------------------------------------------------------------------

# torchrun starts one copy of the script per GPU; the copies share the work.
torchrun --nproc_per_node="$GPUS" pretrain/pretrain.py \
    --dataset "$DATASET" \
    --output_dir "outputs/$NAME" \
    $SIZE \
    --batch_size "$BATCH" \
    --accumulate "$ACCUMULATE" \
    --max_steps 240000 \
    --learning_rate 2e-4 \
    --warmup_steps 30000 \
    --bf16
