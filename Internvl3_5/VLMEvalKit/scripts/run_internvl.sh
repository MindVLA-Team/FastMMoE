#!/bin/bash
set -x

export LMUData="your/data/path"
export REDUCTION_LAYER_IDX=2 # reduce activation after l_v

export VISION_EXPERT_REDUCE_FACTOR=0.5 # reduce ratio p

export TOKEN_MERGE_STRATEGY='hybrid' # routing similarity and attention weights

export BASE_ALPHA=0.5 # C_v = alpha * S_v - (1-alpha) * A_v

export MERGE_RATIO=0.025 # merge ratio

export TOKEN_MERGE_METHOD='mlerp' # mlerp or mean for FastMMoE

export MERGE_LAYER_LOCS="5,8,12" # pruning at layer xxx

export KEEP_TOKEN_RATIO="0.75" # retain ratio after pruning


if [ "$KEEP_TOKEN_RATIO" = "0.75" ]; then
    export KEEP_TOKEN_RATIO="0.91,0.91,0.91"
    export RETAIN_RATIO="075"
elif [ "$KEEP_TOKEN_RATIO" = "0.5" ]; then
    export KEEP_TOKEN_RATIO="0.79,0.79,0.79"
    export RETAIN_RATIO="05"
elif [ "$KEEP_TOKEN_RATIO" = "0.25" ]; then
    export KEEP_TOKEN_RATIO="0.63,0.63,0.63"
    export RETAIN_RATIO="025"
fi

GPU=8
torchrun --nproc-per-node=$GPU run.py --model InternVL3_5-30B-A3B --data MMMU_DEV_VAL --verbose --work-dir './outputs/InternVL3_5-30B-A3B'
