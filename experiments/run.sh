#!/usr/bin/env bash
# Example: bash experiments/run.sh baseline collect
set -euo pipefail
cd "$(dirname "$0")/.."

run=${1:?Choose baseline, broader, baseline-50 or broader-50}
stage=${2:-all}
variant=${3:-2000}
policy_type=lerobot-act
case "$variant" in
    2000) policy="$run"; stages=(collect verify view train rollout compare) ;;
    10000) policy="$run-10k"; stages=(train rollout compare) ;;
    trajectory) policy="$run-trajectory"; policy_type=lerobot-cuptrajectory; stages=(train rollout compare) ;;
    *) echo "Choose 2000, 10000, or trajectory" >&2; exit 2 ;;
esac
if [[ $variant != 2000 ]]; then
    case "$stage" in all|train|rollout|compare) ;; *) echo "Collection and verification belong to the dataset run" >&2; exit 2 ;; esac
fi
case "$run" in
    baseline) task=HCIS-CupStacking-SingleArm-v0; seed=1701 ;;
    broader) task=HCIS-CupStacking-BroaderPoses-SingleArm-v0; seed=1702 ;;
    baseline-50|broader-50)
        case "$stage" in
            all|train|rollout|compare) stages=(train rollout compare) ;;
            *) echo "The assembled datasets support train, rollout, compare or all" >&2; exit 2 ;;
        esac ;;
    *) echo "Expected baseline, broader, baseline-50 or broader-50" >&2; exit 2 ;;
esac
if [[ $stage == all ]]; then
    for stage in "${stages[@]}"; do
        bash experiments/run.sh "$run" "$stage" "$variant"
    done
    exit
fi

dataset="m1461023/cup-$run"
store="stores/cup-$run"
verification="outputs/evidence/$run/verify.json"
if [[ $run == *-50 ]]; then
    store="stores/teleop-50/cup-$run"
    verification="outputs/evidence/teleop-50/cup-$run.json"
fi
checkpoint="outputs/train/$policy/checkpoints/last/pretrained_model"
evidence="outputs/evidence/$policy"
mkdir -p "$evidence" outputs/logs
export PYTHONUNBUFFERED=1
if [[ $stage == collect || $stage == rollout ]]; then
    if [[ -f outputs/setup/native-env.sh ]]; then source outputs/setup/native-env.sh; fi
    source scripts/sim_env.sh
    if [[ -d outputs/torch ]]; then export TORCH_HOME="$PWD/outputs/torch"; fi
elif [[ -f outputs/setup/general-env.sh ]]; then
    source outputs/setup/general-env.sh
else
    source .venv/bin/activate
fi

case "$stage" in
    collect)
        test ! -e "datasets/$dataset" || { echo "Dataset already exists: datasets/$dataset" >&2; exit 1; }
        record() {
            python scripts/datagen/generate.py --task "$task" --seed "$1" --num_demos "$2" --num_envs 3 \
                --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
                --lerobot_dataset_repo_id "$3" 2>&1 | tee "$4"
            grep -Fq "Completed all $2 episodes." "$4"
        }
        if [[ $run == baseline ]]; then
            record "$seed" 48 "$dataset" "outputs/logs/collect-$run.log"
            python experiments/collection_parts.py check "datasets/$dataset" "outputs/logs/collect-$run.log" 48
        else
            for part in first continuation; do
                if [[ $part == first ]]; then part_seed=1702; attempts=33; else part_seed=1703; attempts=9; fi
                part_dataset="$dataset-$part"
                part_log="outputs/logs/collect-broader-$part.log"
                if [[ ! -e "datasets/$part_dataset" ]]; then record "$part_seed" "$attempts" "$part_dataset" "$part_log"; fi
                python experiments/collection_parts.py check "datasets/$part_dataset" "$part_log" "$attempts"
            done
            bash experiments/run.sh broader merge
        fi
        ;;
    merge)
        [[ $run == broader && $variant == 2000 ]]
        python experiments/collection_parts.py merge
        ;;
    verify|compare)
        args=(--store "$store" --spec my_specs/object_pose.ttl --format text)
        if [[ $stage == verify ]]; then
            python experiments/check_demos.py "datasets/$dataset" > "$evidence/demo-quality.csv"
            python scripts/store.py ingest --dataset "datasets/$dataset"
        else
            args+=(--rollout-log "$evidence/rollout.jsonl")
            if [[ $variant != 2000 ]]; then args+=(--no-save --no-figures); fi
        fi
        result=$(mktemp "$evidence/$stage.XXXXXX")
        status=0
        python scripts/store.py "$stage" "${args[@]}" --json "$result" || status=$?
        # The course tool returns 1 for a measured coverage shortfall as well as an error.
        python - "$result" "$stage" "$status" <<'PY'
import json, sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text())
checks = report["checks"]
comparisons = report["comparisons"]
status = int(sys.argv[3])
if sys.argv[2] == "verify":
    assert len(checks) == 1 and checks[0]["axes"] and not checks[0]["errors"], checks
    assert status == int(bool(checks[0]["violations"])), report
else:
    assert status == 0 and not checks and len(comparisons) == 1, report
    c = comparisons[0]
    assert c["axes"] and c["runs"] == 24 and not c["aborted"] and not c["errors"], c
PY
        mv "$result" "$evidence/$stage.json"
        ;;
    train)
        test -s "$verification"
        if [[ $variant == trajectory ]]; then
            CUDA_VISIBLE_DEVICES="" python -m experiments.train_trajectory "$dataset" "$checkpoint" 2>&1 | tee "outputs/logs/train-$policy.log"
        else
            bash experiments/train.sh "$run" "$variant"
        fi
        ;;
    rollout)
        test -s "$checkpoint/model.safetensors"
        log="outputs/logs/rollout-$policy.log"
        python scripts/rollout.py --task eval/cup_stacking_eval.py --policy_type "$policy_type" \
            --policy_checkpoint_path "$checkpoint" --seed 42 --eval_rounds 24 --num_envs 3 \
            --enable_cameras --headless --device cuda --snapshot_dir "$evidence/snapshots" 2>&1 | tee "$log"
        raw_log=$(sed -n 's/^.*\[rollout\] per-episode log: //p' "$log" | tail -1)
        python - "$raw_log" "$checkpoint" <<'PY'
import hashlib, json, sys
from pathlib import Path
header, *runs = map(json.loads, Path(sys.argv[1]).read_text().splitlines())
assert header["checkpoint"] == sys.argv[2] and header["episode_length_s"] == 20 and header["seed"] == 42
assert header["eval_sha256"] == hashlib.sha256(Path("eval/cup_stacking_eval.py").read_bytes()).hexdigest()
assert [r["episode"] for r in runs] == list(range(24))
assert all(r["status"] in ("succeeded", "failed") for r in runs)
PY
        cp "$raw_log" "$evidence/rollout.jsonl"
        ;;
    view)
        export XDG_CONFIG_HOME="$PWD/outputs/viewer/config" XDG_DATA_HOME="$PWD/outputs/viewer/data"
        rerun analytics disable >/dev/null
        lerobot-dataset-viz --repo-id "$dataset" --root "datasets/$dataset" --episode-index 0 \
            --num-workers 0 --batch-size 8 --display-compressed-images --save 1 --output-dir "$evidence"
        png=$(mktemp "$evidence/viewer-XXXXXX.png")
        recording="$evidence/m1461023_cup-${run}_episode_0.rrd"
        if command -v xvfb-run >/dev/null; then
            env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET XDG_SESSION_TYPE=x11 xvfb-run -a -s "-screen 0 1400x900x24 -dpi 96" \
                python experiments/capture_viewer.py "$recording" "$png" > "$evidence/viewer-render.log" 2>&1
        else
            status=0
            rerun "$recording" --bind 127.0.0.1 --window-size 1400x900 --screenshot-to "$png" > "$evidence/viewer-render.log" 2>&1 || status=$?
            # Rerun 0.26.2 can exit 102 during shutdown after writing a complete screenshot.
            if (( status != 0 )); then
                [[ $status == 102 ]] && grep -Fq 'Failed to take store hub from the Viewer' "$evidence/viewer-render.log" || exit "$status"
            fi
        fi
        python -c 'from PIL import Image; import sys; im = Image.open(sys.argv[1]); assert im.format == "PNG" and im.width >= 1000; im.verify()' "$png"
        mv "$png" "$evidence/viewer.png"
        ;;
    *) echo "Expected collect, merge, verify, train, rollout, compare, view, or all" >&2; exit 2 ;;
esac
