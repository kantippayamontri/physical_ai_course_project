#!/usr/bin/env bash
# Reuse the archived CLI exactly, with both output roots isolated from the legacy runs.
set -euo pipefail
run=${1:?specify broader-50 or baseline-50}
case "$run" in broader-50|baseline-50) ;; *) exit 2 ;; esac
root=outputs/matched-v1
test ! -e "$root/train/$run" && test ! -e "$root/train/$run-10k" || exit 1
test ! -e "$root/logs/train-$run.log" || exit 1
mkdir -p "$root/logs" "$root/train"
export CUP_TRAIN_DEVICE=cuda
sed -e "s@outputs/train/@$root/train/@g" -e "s@outputs/logs@$root/logs@g" experiments/train.sh > "$root/logs/$run.sh"
for steps in 2000 10000; do
    bash "$root/logs/$run.sh" "$run" "$steps"
done
