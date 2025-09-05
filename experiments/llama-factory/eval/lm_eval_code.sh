#!/bin/bash
set -ex

log_suffix="olmoe_instruct"
model_list=("/home/test/testdata/models/OLMoE-1B-7B-0125-Instruct")

export HF_ALLOW_CODE_EVAL="1"

required_gpus=8
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

task_log="output/eval_${log_suffix}.log"

> "$task_log"

tasks=("mbpp" "humaneval")

for model_nm in "${model_list[@]}"; do
    echo "Evaluating model: $model_nm"

    for task in "${tasks[@]}"; do
        echo "Running task: $task"

        accelerate launch \
            --num_processes $required_gpus \
            --multi_gpu \
            --mixed_precision bf16 \
            -m lm_eval \
            --model hf \
            --model_args "pretrained=$model_nm" \
            --output_path "output/res_${task}_$(basename "$log_suffix")" \
            --log_samples \
            --task "$task" \
            --batch_size 16 \
            --device "cuda" \
            --gen_kwargs '{"max_length":4096}' \
            --confirm_run_unsafe_code 2>&1 | tee -a "$task_log"
    done
done



