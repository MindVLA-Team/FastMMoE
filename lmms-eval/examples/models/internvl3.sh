# First you need to fork [`InternVL`](https://github.com/OpenGVLab/InternVL)

# cd /path/to/lmms-eval
# python3 -m pip install -e .;

# cd /path/to/InternVL/internvl_chat
# python3 -m pip install -e .;

# python3 -m pip install flash-attn==2.3.6 --no-build-isolation;
export HF_ENDPOINT=https://hf-mirror.com
# export CUDA_VISIBLE_DEVICES=5
# export CUDA_LAUNCH_BLOCKING=1
export REDUCTION_LAYER_IDX=2

export VISION_EXPERT_REDUCE_FACTOR=0.5
export TOKEN_MERGE_STRATEGY='hybrid'
# export TOKEN_MERGE_STRATEGY='none'
export TOKEN_MERGE_METHOD='mlerp'

export MERGE_LAYER_LOCS="5,8,12"
export KEEP_TOKEN_RATIO="0.75"

if [ "$MERGE_LAYER_LOCS_NUMBER" = "01" ]; then
    export MERGE_LAYER_LOCS="5,8,12"
elif [ "$MERGE_LAYER_LOCS_NUMBER" = "02" ]; then
    export MERGE_LAYER_LOCS="2,5,9"
elif [ "$MERGE_LAYER_LOCS_NUMBER" = "03" ]; then
    export MERGE_LAYER_LOCS="8,11,15"
elif [ "$MERGE_LAYER_LOCS_NUMBER" = "04" ]; then
    export MERGE_LAYER_LOCS="18,21,25"
fi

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

TASK=$1
echo $TASK
TASK_SUFFIX="${TASK//,/_}"
echo $TASK_SUFFIX
export CUDA_VISIBLE_DEVICES=5
# export VISION_EXPERT_REDUCE_FACTOR=1.0
accelerate launch --num_processes 1 --main_process_port 12345 -m lmms_eval \
    --model internvl3 \
    --model_args pretrained="/mnt/pfs-mc0p4k/nlu/team/xiaguoyang/models/opengvlab__internvl3_5-30b-a3b"\
    --tasks $TASK \
    --batch_size 8 \
    --log_samples \
    --log_samples_suffix $TASK_SUFFIX \
    --output_path ./logs/ 