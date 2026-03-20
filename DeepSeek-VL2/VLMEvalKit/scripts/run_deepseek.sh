GPU=8
export LMUData="your/data/path"
export REDUCTION_LAYER_IDX=2
export VISION_EXPERT_REDUCE_FACTOR=0.5

export MERGE_LAYER_LOCS="2,5,8"
export TOKEN_MERGE_STRATEGY="hybrid"
export TOKEN_MERGE_METHOD='mlerp'
export BASE_ALPHA=0.3
export MERGE_RATIO=0.05
export KEEP_TOKEN_RATIO="0.91,0.91,0.91"
export ROUTING_SIMILARITY_WINDOW_SIZE=3

WORK_DIR=./outputs/deepseek_vl2

torchrun --nproc-per-node=$GPU run.py --model deepseek_vl2 --data OCRBench ScienceQA_TEST MMBench_DEV_EN MMMU_DEV_VAL HallusionBench AI2D_TEST --verbose --work-dir $WORK_DIR --reuse --judge exact_matching