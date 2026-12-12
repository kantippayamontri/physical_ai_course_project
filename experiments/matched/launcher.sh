#!/usr/bin/env bash
# Cross-check the corrected shared launcher with the unmodified grader.
set -euo pipefail
name=${1:?archived ACT name}
tag=${2:?unique evidence directory}
case "$name" in baseline|baseline-10k|broader|broader-10k) ;; *) exit 2 ;; esac
out="outputs/matched-v1/$tag"
mkdir "$out"
cp -rL "outputs/train/$name/checkpoints/last/pretrained_model" "$out/checkpoint"
python scripts/rollout.py --task eval/cup_stacking_eval.py --policy_type lerobot-act \
    --policy_checkpoint_path "$out/checkpoint" --seed 42 --eval_rounds 24 --num_envs 3 \
    --enable_cameras --headless --device cuda --snapshot_dir "$out/snapshots" 2>&1 | tee "$out/run.log"
log=$(sed -n 's/^.*per-episode log: //p' "$out/run.log" | tail -1)
cp "$log" "$out/rollout.jsonl"
test "$(wc -l < "$out/rollout.jsonl")" -eq 25
