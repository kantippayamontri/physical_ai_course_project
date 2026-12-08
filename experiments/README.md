# Learning to stack cups from evaluation feedback

Kan Tippayamontri · m1461023 · individual Entry Level project

The course repository is pinned at `c167fd01ba2182773e3c1ebc9c0231b60b691536`, Isaac Lab at `4df6560e187f2cc66685b41b21b259f4485d0c22`, Isaac Sim at 5.1.0 and LeRobot at 0.4.4. The public task file is `eval/cup_stacking_eval.py`, SHA-256 `5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf`.

The school requires a single English PDF of at most 15 pages, including references and appendices, and an **in-person English presentation of at most 15 minutes**. The talk covers the task, pipeline and method modifications, and key learnings and insights. For the course ZIP format, the report builder places `report.pdf` at the root of `../m1461023_cp.zip`.

## Final Cup Stacking results

Each 50-demonstration dataset met the minimum of two starts in each of four cells for each cup. Codex operated the simulator keyboard with pose feedback for the targeted collection. Each score links to the 24 individual trials from the course evaluator, which allowed 20 seconds per trial. All 48 Broader-50 evaluation starts were inside the verified pose coverage. [Object Poses specification](../my_specs/object_pose.ttl) · [Course evaluator](../eval/cup_stacking_eval.py)

| Trajectory policy | State-machine demos | Keyboard demos | Seed 42 | Seed 43 |
| --- | ---: | ---: | ---: | ---: |
| Baseline-50 | 37 | 13 | [6/24 (25%)](rollouts/baseline-50-seed42.jsonl) | — |
| Broader-50 | 26 | 24 | [24/24 (100%)](rollouts/broader-50-seed42.jsonl) | [24/24 (100%)](rollouts/broader-50-seed43.jsonl) |

On 8 December 2026, a fresh public checkout installed both course environments and downloaded the pinned artifacts without credentials. The published Broader-50 checkpoint scored **22/24 (91.7%)** in a repeat of seed 42 on the RTX 4090. All 24 starts were inside the verified pose coverage. Twelve starts had exactly the same logged cup positions, lighting and instruction as the original seed-42 run. All twelve succeeded in both runs. [Grader rollout log](rollouts/broader-50-seed42-grader.jsonl) · [Tested source](https://github.com/kantippayamontri/physical_ai_course_project/tree/3c746d4012728d7bec788fe106652590d4fd6227)

Before adding the targeted demonstrations, the original baseline and broader policies scored 5/24 and 19/24 respectively on seed 42. The original checkpoint and datasets are available in the [earlier experiment](#run-the-original-published-checkpoint).

## Download the final datasets and checkpoint

Both datasets contain 50 demonstrations and have a `v3.0` tag for LeRobot. The model includes the weights, configuration, training settings and both processors. [Baseline-50 dataset](https://huggingface.co/datasets/kantipTH/physical-ai26-cup-baseline-50/tree/ad5e5435e014ef2ab0b0fa86a6a78f108e563a2a) · [Broader-50 dataset](https://huggingface.co/datasets/kantipTH/physical-ai26-cup-broader-50/tree/5093dea5f046ea89b9b3b52310b4eb9b5277f29b) · [Broader-50 checkpoint](https://huggingface.co/kantipTH/physical-ai26-cup-broader-50-trajectory/tree/9cd7f4815248138f1cfaa9d37e3d4dbb06585ae2)

From a fresh checkout with the [course environments installed](../docs/getting_started.md), download the evaluated revisions in the general environment.

```bash
hf download kantipTH/physical-ai26-cup-baseline-50 --repo-type dataset \
    --revision ad5e5435e014ef2ab0b0fa86a6a78f108e563a2a --local-dir datasets/m1461023/cup-baseline-50
hf download kantipTH/physical-ai26-cup-broader-50 --repo-type dataset \
    --revision 5093dea5f046ea89b9b3b52310b4eb9b5277f29b --local-dir datasets/m1461023/cup-broader-50
hf download kantipTH/physical-ai26-cup-broader-50-trajectory \
    --revision 9cd7f4815248138f1cfaa9d37e3d4dbb06585ae2 --local-dir checkpoints/broader-50-trajectory
```

To evaluate the downloaded checkpoint, run the official 24 trials from the repository root in the simulator environment.

```bash
source scripts/sim_env.sh
python scripts/rollout.py --task eval/cup_stacking_eval.py --policy_type lerobot-cuptrajectory \
    --policy_checkpoint_path checkpoints/broader-50-trajectory --seed 42 --num_envs 3 \
    --eval_rounds 24 --enable_cameras --headless --device cuda
```

## Run the original published checkpoint

Clone the project and its pinned Isaac Lab submodule. On a supported Linux/NVIDIA workstation, install the course simulator environment following the [setup guide](../docs/getting_started.md). The commands below use the Hugging Face CLI included in that environment.

```bash
git clone --recurse-submodules https://github.com/kantippayamontri/physical_ai_course_project.git
cd physical_ai_course_project
make install-sim
source scripts/sim_env.sh
hf download kantipTH/physical-ai26-cup-broader-trajectory \
    --revision 7117f7e9b31528a90ccab0e76a30f76d140d3972 --local-dir checkpoints/broader-trajectory
python scripts/rollout.py --task eval/cup_stacking_eval.py --policy_type lerobot-cuptrajectory \
    --policy_checkpoint_path checkpoints/broader-trajectory --seed 42 --num_envs 3 \
    --eval_rounds 24 --enable_cameras --headless --device cuda
```

The evaluator prints the path of the per-trial JSONL in `outputs/rollout/`. The six-checkpoint comparison uses the original 19/24 result. A fresh checkout using anonymously downloaded model files and the installed Isaac Sim runtime scored 20/24 on a second run with the same settings. Eighteen logged starts matched exactly and had the same outcome in both runs. [Reference evaluation](broader-trajectory-public.jsonl) · [Public download evaluation](broader-trajectory-public-rerun.jsonl)

To inspect the demonstrations or repeat the coverage analysis, download these exact dataset revisions. Both repositories also carry the `v3.0` tag used by the LeRobot dataset reader. Use the general environment for the verification stage below.

```bash
hf download kantipTH/physical-ai26-cup-baseline --repo-type dataset \
    --revision 7940a0aa6c9de8754ef2dffad39a2977aad7605b --local-dir datasets/m1461023/cup-baseline
hf download kantipTH/physical-ai26-cup-broader --repo-type dataset \
    --revision dbb2beac40a1494ff39e1bb0c9064402f1c604dd --local-dir datasets/m1461023/cup-broader
```

## Data and evaluation

| Collection | Completed attempts | Saved episodes | Frames per camera | Public geometry ever / final | Verified pose cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 48 | 37 | 22,015 | 37 / 37 | 5/8 |
| Broader | 42 | 26 | 15,470 | 26 / 25 | 6/8 |

The original seed was 1701. The broader collector completed 33 attempts at seed 1702 and nine at seed 1703. Two additional three-environment batches ended in GPU firmware timeouts, bringing the total initiated attempts to 48. Training uses only the successful saved episodes. The original broader recording parts and logs are preserved in `datasets/m1461023/cup-broader-{first,continuation}/` and `outputs/logs/collect-broader-{first,continuation}.log`. The LeRobot merge checked frame, episode and task alignment, both RGB cameras, joint states and actions at the boundaries. The original and merged datasets retain the course feature schema.

The public evaluator uses seed 42, three parallel environments and a 20-second timeout. All four ACT checkpoints encountered the same 24 starting conditions. The original dataset covers four of those starts and the broader dataset covers 12. A success resets its environment early, so a shared seed can produce different later starts across policies. Each raw rollout log records the public evaluator hash, cup positions, lighting, instruction and outcome. The earlier camera-free experiment is in `experiments/pilot/`.

| Policy | All public trials | Inside pose coverage | Beyond pose coverage |
| --- | ---: | ---: | ---: |
| Original ACT, 2,000 and 10,000 updates (each) | 0/24 | 0/4 | 0/20 |
| Broader ACT, 2,000 and 10,000 updates (each) | 0/24 | 0/12 | 0/12 |
| Original trajectory regression | 5/24 | 1/5 | 4/19 |
| Broader trajectory regression | 19/24 | 9/10 | 10/14 |

All six evaluations finished, for 144 logged trials. The two trajectory runs had three starts with identical cup positions, lighting and instructions. On those three, the original-data model timed out and the broader-data model stacked the cups each time. The report shows the matched first trial and a failed placement from the broader-data model.

The trajectory models use the two cup centroids in the wrist image and the measured seventh joint angle to predict 595 steps. Each step has seven arm joint targets and one gripper command. Training uses only demonstration images, state and actions. The leave-one-episode-out mean absolute arm errors were 0.0052 rad on the original set and 0.0109 rad on the broader set. Each training run loads its saved LeRobot checkpoint and processors and checks the opening actions. The course public score and this offline action metric are reported separately.

A second offline check tests every ACT checkpoint on eight fixed frames from every episode in the other dataset. It applies the deployed image resize and checkpoint processors, selects the first action in a fresh chunk, and measures the seven-arm-joint MAE in radians and gripper-sign accuracy. The recorded observations, actions and source dataset differ from those used to fit that policy. Results are in `outputs/evidence/act-transfer.json`.

## Reproduction

Run commands from the repository root. On this workstation the general and simulator environments have native library settings in `outputs/setup/general-env.sh` and `outputs/setup/native-env.sh`. The runner uses them when present. It protects existing datasets and training directories. Run individual stages to continue an existing experiment.

For a fresh recording, use the following with `run=baseline` and then `run=broader`. Each recorder uses the course scripted controller. The broader collector reproduces the 33 and nine completed attempts separately and merges them with LeRobot. Verification compares initial cup positions against `my_specs/object_pose.ttl`. The two-by-two grids require two accepted demonstrations per cell.

```bash
run=baseline
bash experiments/run.sh "$run" collect
bash experiments/run.sh "$run" verify
bash experiments/run.sh "$run" view
bash experiments/run.sh "$run" train
bash experiments/run.sh "$run" rollout
bash experiments/run.sh "$run" compare
```

The 10,000-update ACT run resumes the saved 2,000-update model and AdamW optimizer. `CUP_TRAIN_DEVICE=cpu` selects the CPU for training. The original used CUDA and the broader run used CPU after the graphics-driver fault. Public rollouts require the Isaac Sim renderer.

```bash
bash experiments/run.sh "$run" train 10000
bash experiments/run.sh "$run" rollout 10000
bash experiments/run.sh "$run" compare 10000

bash experiments/run.sh "$run" train trajectory
bash experiments/run.sh "$run" rollout trajectory
bash experiments/run.sh "$run" compare trajectory
```

The best public checkpoint is `outputs/train/broader-trajectory/checkpoints/last/pretrained_model/`, with local artifact revision `cd9993144a711d4f2da3bc4afcff51d4911301b3`. The published model revision is `7117f7e9b31528a90ccab0e76a30f76d140d3972`. The course runner removes the training-only `use_peft: false` setting on first load. The trained and evaluated revisions have identical weights and processors. The runner loads the `lerobot-cuptrajectory` implementation from `scripts/cup_trajectory.py`. To reproduce its score, run `bash experiments/run.sh broader rollout trajectory` followed by `bash experiments/run.sh broader compare trajectory`. The following course command checks how many original ACT starts are covered by the broader dataset.

```bash
source outputs/setup/general-env.sh
python scripts/store.py compare --store stores/cup-broader --spec my_specs/object_pose.ttl \
    --rollout-log outputs/evidence/baseline/rollout.jsonl --no-save --no-figures --format text \
    --json outputs/evidence/broader/original-public-starts.json
```

## Verify and train on the expanded datasets

The 50-episode sets in `datasets/m1461023/cup-baseline-50/` and `datasets/m1461023/cup-broader-50/` include keyboard demonstrations with different durations. The trajectory trainer aligns the final grasp and release to frames 235 and 515 of the original 595-frame trajectory. It interpolates the seven arm targets and holds each recorded gripper command until the next command. Earlier grasp attempts stay in the training examples.

Run the [dataset verification commands](../README.md#verify-the-published-cup-stacking-datasets) to create the JSON for both datasets. From the repository root in the general environment, choose a dataset and fit its policy. Each new checkpoint has its own directory under `outputs/train/`.

```bash
run=broader-50  # use baseline-50 for the other dataset
bash experiments/run.sh "$run" train trajectory
bash experiments/run.sh "$run" rollout trajectory
bash experiments/run.sh "$run" compare trajectory
```

## Evidence and report

| Artifact | Local location |
| --- | --- |
| Versioned LeRobot datasets | `datasets/m1461023/cup-baseline/`, `datasets/m1461023/cup-broader/` |
| Verification results and per-episode geometry | `outputs/evidence/<dataset>/verify.json`, `demo-quality.csv` |
| Course heatmaps | `stores/cup-<dataset>/figures/` |
| Native viewer and actual RGB frames | `outputs/evidence/baseline/viewer.png`, `.rrd`, `demo-*.png` |
| Training configurations, losses and weights | `outputs/logs/train-<run>.log`, `outputs/train/<run>/checkpoints/` |
| Public evaluations | `outputs/evidence/<run>/rollout.jsonl`, `compare.json`, `snapshots/` |
| Clonable local artifact repositories | `outputs/revisions/*.git`, `outputs/evidence/revisions.json` |

The revisions manifest records both datasets and all six evaluated checkpoints. On two boots the RTX 4090 with the open NVIDIA 580.196.07 kernel module logged a GSP RPC timeout (Xid 119) during collection. The four follow-up evaluations completed with the proprietary module at the same version and GSP firmware disabled. The earlier kernel evidence is in `outputs/setup/gpu-driver580-timeout.log` and `outputs/setup/gpu-second-timeout.log`. The follow-up run log and driver check are in `outputs/setup/public-after-driver.log` and `outputs/setup/gpu-proprietary-public.log`.

After updating the report text, figures and public links, build it using the saved evidence and the Typst report environment. The builder checks the page count, section order, student ID and public revision links. It also checks that the ZIP contains a single file, `report.pdf`, whose bytes match the compiled PDF.

```bash
source outputs/setup/general-env.sh
python experiments/report_figures.py
CUDA_VISIBLE_DEVICES="" python experiments/check_transfer.py
python experiments/snapshot_artifacts.py
outputs/report-tools/bin/python experiments/package_report.py
```
