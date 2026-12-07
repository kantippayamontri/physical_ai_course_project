# Cup Stacking keyboard collection implementation plan

> **For agentic workers:** Use `superpowers:executing-plans` to implement these checkboxes on the workstation. `superpowers:subagent-driven-development` is also available for independent code tasks. Run the simulator sessions sequentially on the single GPU.

**Goal:** Produce two local datasets of exactly 50 successful Cup Stacking demonstrations each. Both must pass all eight object-position coverage checks.

**Architecture:** Record each new keyboard demonstration separately. Log its operator, starting positions, and outcome, then merge accepted recordings with their respective originals. Run the course verifier on each final dataset.

**Tech stack:** Isaac Sim 5.1.0, Isaac Lab, `FrankaKeyboard`, LeRobot 0.4.4 (v3 datasets), and the course RDF/OWL/SHACL verification tools.

**Spec:** [Approved collection design](../specs/2026-12-08-cup-stacking-keyboard-50-design.md)

## Recorded results

Codex collected 36 successful demonstrations with pose-assisted keyboard control in Isaac Sim. Baseline accepted 13 of 15 new attempts. Broader accepted 23 of 26. The two resulting datasets each have 50 unique episodes and pass all eight course object-position checks.

All 36 additions finish stacked after release. Original broader episode 16 reached a stack and then slipped. The existing policy evaluation belongs to the earlier datasets. [Local verification, camera views and episode sources](../../../outputs/evidence/teleop-50/summary.md)

## Global constraints

- Work from `physical-ai26-course-project/`. Use `.venv-sim` for recording and `.venv` for dataset checks and merging. Use local storage under `datasets/m1461023/`.
- Drive the Franka by choosing keyboard moves from live feedback. The pilot used Codex, a terminal keyboard adapter, and simulator pose feedback. Record the actual operator and input method. Only the original scripted episodes count as state-machine demonstrations.
- Preserve the original datasets, the public evaluator, and `my_specs/object_pose.ttl`. Write the two expanded versions under fresh names. Exclude manual practice folders and the two component folders already included in `cup-broader`.

## Targets and starting squares

| Final dataset | Saved and eligible | Successful keyboard episodes to collect | Final composition |
| --- | --- | ---: | --- |
| `cup-baseline-50` | 37 in `cup-baseline` | **13** | 37 scripted + 13 keyboard |
| `cup-broader-50` | 26 in `cup-broader` + 1 in `cup-teleop-targeted-01` | **23** | 26 scripted + 24 keyboard |

**36 new successes** complete the collection. The table below counts where the blue cup starts. Left/right refer to lower/higher simulator x, lower/upper to lower/higher y. Each cup needs at least two starts in each square. The allocation is a collection target. The final counts and verifier determine acceptance.

| Blue-cup square | Baseline now | Baseline to add | Broader including pilot now | Broader to add |
| --- | ---: | ---: | ---: | ---: |
| Lower left (`LL`) | 0 | 5 | 4 | 8 |
| Lower right (`LR`) | 1 | 4 | 8 | 4 |
| Upper left (`UL`) | 0 | 4 | 2 | 10 |
| Upper right (`UR`) | 36 | 0 | 11 | 1 |

The original baseline passes 5/8 checks. Pink passes 4/4 and blue passes 1/4. For broader, the pilot filled blue `UL` and pink `LL`, bringing the original 6/8 to 8/8 across 27 episodes. Two older blue starts lie outside the grid, which explains why the broader blue column sums to 25. For the 23 new broader pink starts, aim for 10 `LL`, 1 `LR`, 6 `UL`, and 6 `UR` while respecting cup separation.

## Review focus

| Failure mode | Check |
| --- | --- |
| A target uses the wrong coordinates or the cup settles across a grid line | Test offset conversion and classify the actual first recorded frame in Tasks 1–3. |
| A save key records a dropped cup | Check geometry after release and withdrawal in Task 2 and for every new episode in Task 3. |
| Restarting a session double-counts a partial recording or the pilot | Reconcile attempt IDs before restarting and reject duplicate sources in Tasks 2 and 4. |
| A merge shifts a camera, task label, or action at an episode boundary | Decode both views and compare source and merged boundary frames in Task 4. |
| A passing pose report hides an old out-of-grid start or a slip | Keep the coverage warnings and separate ever-stacked and final-frame counts in Task 5. |

## Files used during implementation

| File or directory | Purpose |
| --- | --- |
| `experiments/teleop50_record.py` (planned) | Apply collection-only starting squares and send operator key events to the existing `scripts/teleop.py` recorder. |
| `experiments/collection_parts.py` | Reuse its LeRobot merge and camera-boundary checks. Add a command that reads accepted keyboard episodes from the attempt log. |
| `tests/test_teleop50.py` (planned), `Makefile` | Test coordinate conversion, source selection, and retry behavior. Register the new module in the existing test target. |
| `outputs/evidence/teleop-50/` | Store `attempts.csv`, per-episode checks, the final episode-to-source map, and verification JSON. |
| `stores/teleop-50/` | Store the RDF, findings, and coverage figures for each final dataset. |

## Task 1 — Prepare targeted keyboard recording

- [x] Add a failing test in `tests/test_teleop50.py` for converting a named square to x/y reset offsets. Use the object’s nominal position from the selected task config. Blue splits at x = 8.90 m, pink at x = 9.10 m, and both split at y = 6.48 m. Inset each 10 cm square by 1 cm on every edge. Baseline blue `LL` must give x offsets `[-0.14, -0.06]` and y offsets `[-0.13, -0.05]` within floating-point tolerance. Also test the broader origin and a baseline request that leaves pink at its default.
- [x] Implement `experiments/teleop50_record.py`. Adapt the pilot’s terminal input from `/tmp/cup-teleop.BZUui1/terminal_teleop.py` into the repository. Its interface is a key or simultaneous keys followed by a step count. Dispatch press/release events to `FrankaKeyboard` in the robot base frame. Keep the course recorder responsible for states, actions, videos, and metadata.
- [x] Replace the pilot’s fixed reset box with required `--blue-cell` and optional `--pink-cell`, each accepting `LL`, `LR`, `UL`, or `UR`. Consume those two flags before forwarding the course flags to `scripts/teleop.py`. Change only x/y in the requested object’s `domain_randomize_0.params["pose_ranges"]`. Keep the 0.11 m minimum separation and the task’s lighting and instruction sampling. Run `rtk proxy .venv/bin/python -m pytest -q tests/test_teleop50.py` and confirm the offset tests pass.

## Task 2 — Record and check the first missing baseline start

- [x] Create `outputs/evidence/teleop-50/attempts.csv`. Reserve one row before each attempt with dataset, attempt ID, seed, task ID, raw dataset path, operator, input method, and requested squares. Update it with actual frame-zero cup coordinates and squares, outcome, rejection reason if applicable, and geometry results. Start baseline seeds at `20001` and broader seeds at `30001`. Increment within each group for every attempt, including failures.
- [x] Start with baseline blue `LL` and default pink. Run the following from the repository root **after Task 1**. Use a fresh folder for each attempt. `--num_demos 1` ends the recording after one saved episode.

```bash
rtk proxy bash -c 'source outputs/setup/native-env.sh && source scripts/sim_env.sh && exec python experiments/teleop50_record.py \
  --task HCIS-CupStacking-SingleArm-v0 --blue-cell LL \
  --teleop_device keyboard --num_envs 1 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --num_demos 1 --seed 20001 \
  --lerobot_dataset_repo_id m1461023/teleop50-baseline-0001'
```

- [x] Press `B` to start. Use `W/S`, `A/D`, and `J/K` to approach the blue cup, `M` to close, then lift and move above the pink cup. Lower, press `C` to release, withdraw the gripper, and allow the cups to settle. Use `N` to request a save. Use `R` to discard a failed attempt, then close that session and reserve a fresh ID and seed. For an interrupted session, reconcile its raw folder and log before counting or retrying.
- [x] Check the saved episode with the command below. Accept it when `graded_pose_seen=1`, `graded_final_pose=1`, and playback shows the blue cup resting on the pink cup after release. The public geometry is `abs(dx) ≤ 0.02 m`, `abs(dy) ≤ 0.02 m`, and `0.08 m ≤ dz ≤ 0.10 m`. Keep the pilot’s extra save checks for an open gripper and blue-cup speed below 0.02 m/s. Read the actual starting positions and credit the observed square if it has an open slot. The first accepted episode counts toward the 13.

```bash
rtk proxy .venv/bin/python experiments/check_demos.py datasets/m1461023/teleop50-baseline-0001
```

To inspect the stack from both cameras, open the two MP4s in the shard’s `videos/observation.images.front/chunk-000/` and `videos/observation.images.wrist/chunk-000/` directories.

## Task 3 — Finish both collections

- [x] Fill the baseline’s gaps first. Count two successful blue `LL` starts, two `UL`, and one more `LR`, including the first accepted attempt. Together with the original episodes, those five cover all three missing squares. Use the remaining eight successes to reach the baseline allocation above, for **13 accepted additions**.
- [x] Collect **23 accepted broader additions**. Use the same launcher with `--task HCIS-CupStacking-BroaderPoses-SingleArm-v0`, e.g. `--blue-cell UL --pink-cell LL --seed 30001 --lerobot_dataset_repo_id m1461023/teleop50-broader-0001` for its first attempt. Keep the camera and recorder flags from Task 2. Vary the starts within each square and use both cups’ observed counts to choose the next pairing.
- [x] After every save, repeat the geometry and camera checks in Task 2. Keep rejected or incomplete attempts outside the merge list. On restart, validate any finished but unlogged shard, mark incomplete runs as interrupted, and advance past every reserved ID. Stop each collection when its accepted count is reached. The earlier `cup-teleop-targeted-01` counts only in the broader starting total.

## Task 4 — Assemble two independent 50-episode datasets

- [x] Test the accepted-source selection against a duplicate pilot, a repeated episode under another path, and a partially written shard. Each must be rejected or excluded. Test that re-running with the same completed log yields the same ordered source list. Require 13 unique new baseline episodes and 23 unique new broader episodes. Reject overlaps across the two lists. Use source episode IDs and a digest of each episode’s ordered actions and recorded cup positions to detect copies.
- [x] Extend `experiments/collection_parts.py` with `merge-keyboard-50 ATTEMPTS_CSV`. Reuse its staging-directory pattern and `lerobot.datasets.dataset_tools.merge_datasets`. For baseline, put the 37 originals first and append the 13 accepted shards. For broader, put the 26 originals first, the pilot at index 26, and the 23 accepted shards at indices 27–49. Write the ordered source map alongside the log.
- [x] In staging, check 50 contiguous episode indices, each episode’s frame indices, the sum of source frame counts, finite 9-value states and 8-value actions, and both 640×480 RGB streams at 60 FPS. Preserve the true episode lengths. The pilot has 821 frames and the scripted examples have 595. Check task text and both decoded views, states, and actions against the first and last source frames at every episode boundary. Rename each validated dataset to its final path. On rerun, compare an existing final output against its sources before reusing it.

```bash
rtk proxy bash -c 'source outputs/setup/general-env.sh && python experiments/collection_parts.py merge-keyboard-50 outputs/evidence/teleop-50/attempts.csv'
```

## Task 5 — Verify the final datasets and save the evidence

- [x] Run the following from the repository root after merging. Each directory gets its own verification store. Save the JSON, RDF, coverage figures, and geometric results for each dataset.

```bash
rtk proxy bash -c 'set -e
source outputs/setup/general-env.sh
for name in cup-baseline-50 cup-broader-50; do
  python scripts/store.py ingest --dataset "datasets/m1461023/$name" --stores stores/teleop-50
  python scripts/store.py verify --store "stores/teleop-50/$name" \
    --spec my_specs/object_pose.ttl --format text --json "outputs/evidence/teleop-50/$name.json"
  python experiments/check_demos.py "datasets/m1461023/$name" > "outputs/evidence/teleop-50/$name-geometry.csv"
done'
```

- [x] Require `Episodes: 50`, blue `4/4`, pink `4/4`, and `RESULT: coverage spec met` for **both** datasets. Archive the two older out-of-grid blue starts in the broader findings. Check the geometry CSVs separately. Expected ever-stacked/final-stacked counts are **50/50 and 50/50** for baseline, **50/50 and 49/50** for broader. The one historical slip is original broader episode 16. Every new keyboard episode must pass both geometry columns.
- [x] Run `rtk proxy make test`. Save the attempt log, final source map, and links to both sets of findings under `outputs/evidence/teleop-50/`. Label `cup-baseline-50` as a targeted extension when comparing it with the original 37. Associate existing policy scores with their original training sets. Any claim about a policy trained on the 50-episode datasets needs a separate training and evaluation run.
