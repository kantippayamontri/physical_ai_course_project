#!/usr/bin/env bash
# Run from the repository root in the general environment.
set -euo pipefail

run=${1:?Choose baseline, broader, baseline-50 or broader-50}
case "$run" in baseline|broader|baseline-50|broader-50) ;; *) exit 2 ;; esac
updates=${2:-2000}
device=${CUP_TRAIN_DEVICE:-cuda}
if [[ $device == cpu ]]; then
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
fi
mkdir -p outputs/logs
if [[ $updates == 10000 ]]; then
    source_config="outputs/train/$run/checkpoints/002000/pretrained_model/train_config.json"
    target="outputs/train/$run-10k"
    test -s "$source_config" && test ! -e "$target" || { echo "Check $source_config and $target before resuming" >&2; exit 1; }
    save_freq=10000
    if [[ $device == cpu ]]; then save_freq=2000; fi
    lerobot-train --config_path="$source_config" --resume=true --policy.device="$device" --steps=10000 --save_freq="$save_freq" \
        --job_name="cup-$run-10k" --output_dir="$target" --wandb.enable=false --policy.push_to_hub=false \
        2>&1 | tee "outputs/logs/train-$run-10k.log"
    exit
fi
[[ $updates == 2000 ]] || { echo "Choose 2000 or 10000 updates" >&2; exit 2; }
dataset="m1461023/cup-$run"
features='{"observation.state":{"type":"STATE","shape":[9]},"observation.images.front":{"type":"VISUAL","shape":[3,120,160]},"observation.images.wrist":{"type":"VISUAL","shape":[3,120,160]}}'
resize='{"resize":{"weight":1.0,"type":"Resize","kwargs":{"size":[120,160],"antialias":false}}}'

lerobot-train \
    --dataset.repo_id="$dataset" --dataset.root="datasets/$dataset" \
    --dataset.image_transforms.enable=true --dataset.image_transforms.tfs="$resize" \
    --policy.type=act --policy.device="$device" --policy.input_features="$features" \
    --policy.chunk_size=60 --policy.n_action_steps=24 --policy.use_vae=false \
    --policy.dim_model=256 --policy.dim_feedforward=1024 --policy.n_heads=4 \
    --policy.n_encoder_layers=3 --policy.n_decoder_layers=1 \
    --policy.optimizer_lr=0.0001 --policy.optimizer_lr_backbone=0.00003 \
    --batch_size=12 --num_workers=6 --steps=2000 --seed=17 \
    --log_freq=25 --save_freq=1000 --eval_freq=0 \
    --policy.push_to_hub=false --wandb.enable=false \
    --job_name="cup-$run" --output_dir="outputs/train/$run" \
    2>&1 | tee "outputs/logs/train-$run.log"
