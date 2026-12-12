# Reproduce the matched Cup Stacking study

[Results](../../FINAL_EXPERIMENT_SUMMARY.md) · [Plan](../../EXPERIMENT_PLAN.md) · [Audit](../../EXPERIMENT_AUDIT.md) · [ACT diagnostics](../../ACT_DIAGNOSTICS.md) · [All revisions and SHA-256 digests](resources.json)

## Start here

Use the GitHub revision linked in the report. From that page, copy the 40-character commit from the URL after /tree/. For a new clone the following commands use the current public branch. For the exact submitted version, run `git checkout --detach <commit>` after cloning.

~~~bash
git clone https://github.com/kantippayamontri/physical_ai_course_project.git
cd physical_ai_course_project
uv venv --python 3.11 .venv-analysis
uv pip install --python .venv-analysis/bin/python -r experiments/matched/requirements-analysis.txt
source .venv-analysis/bin/activate
bash experiments/matched/reproduce.sh analysis
~~~

Use Linux with Bash, Git, uv and the Liberation Sans font. The CPU check requires no Hub login, simulator, CUDA or submodule checkout. It downloads about 800 MB and writes a new directory under `outputs/matched-v1/recheck-*`. It verifies frozen starts, reset states, checkpoint hashes and 2,040,000 recorded steps. It recomputes 13 matched CSVs, nine historical camera-control CSVs, Wilson intervals and 36 paired tests. The script compares those tables to the release byte for byte and regenerates 18 plots. The PDF uses the archived figures to preserve their layout. Rendering and floating-point formatting can vary across hosts. The separate 14th matched CSV checks opening images and requires the LeRobot environment below.

For the PDF and source tables alone, use `bash experiments/matched/reproduce.sh report` instead. This downloads about 9 MB. The script uses the checkout commit and its timestamp in the PDF. A fresh simulation can produce different images and success counts.

## Public files

- [Evidence archives](https://huggingface.co/datasets/kantipTH/physical-ai26-cup-matched-evidence/tree/d44bea2dd2c6da4968682e3d7a8d60d57154d657) include rollout traces, initial states, logged losses, attempt records, camera evidence, figures and tables. Archive paths are relative to the project root.
- [All 21 checkpoints](https://huggingface.co/kantipTH/physical-ai26-cup-matched-checkpoints/tree/21e8ffcc452e287f725c78b1cc938ec4cfbbcb09) include eight ACT policies and 13 trajectory policies. Targeted 2 is at the root with processors. It had 98/100 first hits and 62/100 sustained outcomes on the supplementary sample. [Broader-50](https://huggingface.co/kantipTH/physical-ai26-cup-broader-50-trajectory/tree/9cd7f4815248138f1cfaa9d37e3d4dbb06585ae2) is the archived public 24/24 policy.
- [The manifest](resources.json) lists all ten LeRobot v3.0 datasets. The six merged ones contain the same 26 original episodes followed by 24 accepted additions. Do not split the six datasets across training and testing. Random 2 is intentionally preserved with one failed coverage check.
- `python -m experiments.matched.download` accepts one group. Use `report` for tables and report inputs, `models` for inference files, `analysis` for both plus training records and traces, `datasets` for the ten training datasets, `observations` for additional sensor images, or `all` for everything. Each download uses an immutable Hub revision. Matching files can be reused. Different existing files stop the command. Use a fresh checkout, keep assertions enabled and allow at least 10 GB for the full release before installing ML dependencies.

## Refit the released policies

From the same checkout, install FFmpeg and use the project environment with LeRobot 0.4.4. Make sure TorchCodec can find the FFmpeg shared libraries. The refit decodes opening frames from all ten published datasets, checks features, actions, joint homes and poses against the archived fit inputs and compares each fitted policy tensor with the evaluated checkpoint. Absolute tolerance is 1e-6 and relative tolerance is 1e-5.

~~~bash
python -m experiments.matched.download all
deactivate
make install-dev
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
CUDA_VISIBLE_DEVICES="" python -m experiments.matched.ridge refit --published
python -c 'from experiments.matched.audit import audit; audit("audit-check")'
python -c 'from experiments.matched.validate import check_old; check_old()'
python -c 'from experiments.matched.validate import ROOT, check_images; check_images(ROOT/"refit","control-eval","random1 targeted1 random2 targeted2 random3 targeted3".split())'
cmp outputs/matched-v1/{refit,tables}/sensor_checks.csv
python -c 'from experiments.matched.diagnostics import ROOT, run; run(ROOT/"diagnostic-check")'
python -c 'from experiments.matched.validate import check_launcher; check_launcher("corrected-broader-10k","broader-10k")'
~~~

These commands write to new directories. Run them once per checkout. `check_old()` checks 93 historical hashes. The released history contains the collection and training entries parsed by the audit. Unfiltered workstation logs, optimizer states, all rejected videos and the original submission are excluded. The archived keyboard operations cannot be repeated exactly. The merged training data and recorded measurements permit independent refitting and analysis.

## Read the existing evidence first

- [Scenario file](scenarios.json) and [digest](scenarios.sha256) lock P000–P099. Seed 618203. The generator uses independent streams for positions, light and reference form. Public reset code permits at most five redrawn pairs. Recreating the frozen stream took at most two retries, with no effect from imposing that cap. It reproduces the distribution of the supplied task, not its sequence under the standard three-slot launcher. Never regenerate this file to improve a score. The grader and its hash are checked by freeze.locked().
- The tables in `outputs/matched-v1/tables` include trials, summary, regions, pairs, distance quartiles, spatial statistics, occupancy, training positions, leave-one-out results, collection, replicates, attempts, acceptance and sensor checks. The replicate table uses the sample standard deviation over collection seeds. The acceptance plot groups attempted poses by observed cell and excludes out-of-grid values for the relevant cup. Qualifying surplus is counted there. Files in `outputs/matched-v1/figures` contain SVG, PNG and raw loss series. The course runs remain in outputs/evidence and the archived numeric audit in outputs/matched-v1/audit. The 24-start ACT control has separate tables in outputs/matched-v1/restored. Its fresh and archived first images are controls on the earlier public starts. They are never mixed with the 100 held-out starts. The diagnostic CSVs are in outputs/matched-v1/diagnostics and teacher01.
- [Original public links](../public_resources.json) include exact revisions. The four original LeRobot datasets live under datasets/m1461023/cup-{baseline,baseline-50,broader,broader-50}. The two historical 50-episode collections contain the original episodes first. Historical ACT and ridge checkpoints live in outputs/train. The prefix before "-trajectory" or "-10k" is the dataset label. Keep the original outputs/logs, outputs/evidence, parent PDFs and the original submission intact.
- New LeRobot recordings are in datasets/matched-v1. The release supplies each merged directory ending in "-50". A fresh collection also creates a 24-episode directory. Original 26 first, additions second. Look up the source tag in tables/collection.csv. The trailing r on a recording denotes a full deterministic restart after interruption. Incomplete original directories remain separate. Each tag under outputs/matched-v1 holds attempts.jsonl, per-batch trajectories, yaw offsets, episode provenance and course verification. Fresh verification stores go in stores/matched-v1.
- New weights are under outputs/matched-v1/train, fits and controls. Each matched model's checkpoint.json identifies its actual tensor file and digest. To load an ablation or prospective arm, instantiate CupTrajectoryPolicy using the historical Broader-50 architecture config and replace **all** tensors using strict loading, as in matched.ridge. Inactive feature coefficients are zero. No fitted Broader-50 weights survive the replacement.
- An independent replay check, [verify.py](verify.py), reads the tensors without importing the stage classifier. It validates the SHA-256 digests, actual reset states and time-step geometry, recomputes the two endpoints, and cross-checks every Wilson interval and exact paired test against SciPy. The main output is tables/checks.json.
## Fresh simulator runs

Use a second, empty checkout for new experiments. Leave the downloaded reference tree intact. From the original checkout with the full download, prepare a sibling checkout pinned to the same revision. Copy only historical inputs so that new run names remain available.

~~~bash
git clone --no-hardlinks . ../cup-simulation
git -C ../cup-simulation checkout --detach "$(git rev-parse HEAD)"
mkdir -p ../cup-simulation/{datasets,outputs/matched-v1}
cp -r datasets/m1461023 ../cup-simulation/datasets/
cp -r outputs/{evidence,logs,train} ../cup-simulation/outputs/
cd ../cup-simulation
make install-dev
make install-sim
~~~

The measured host used Ubuntu, an NVIDIA RTX 4090, driver 580.196.07, Isaac Sim 5.1.0, Isaac Lab v2.3.2 and LeRobot 0.4.4. The Isaac Lab commit is 4df6560e187f2cc66685b41b21b259f4485d0c22. See outputs/matched-v1/environment.json in the reference tree for both original environments. The CPU check uses its own pinned dependencies. Run GPU jobs sequentially. Cache the required ResNet backbone and simulator assets before using offline mode. The historical source revision was b3bff09e1f1ab9167ca8c8096c79cfdf0b5ffabb. The current simulator launcher flushes the renderer on resets. Keep the grading file unchanged.

In a general shell, use the following setup. On other hosts activate the equivalent project virtual environment with its FFmpeg libraries and local packages available.

~~~bash
source .venv/bin/activate
export TORCH_HOME="$PWD/outputs/torch"
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
python -c 'from experiments.matched.freeze import locked; print(len(locked()))'
make test
~~~

In a separate simulation shell use the same project directory. The Isaac modules are launched only by the simulator commands.

~~~bash
source scripts/sim_env.sh
export TORCH_HOME="$PWD/outputs/torch"
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
~~~

## Commands for a new reconstruction

### 1. Audit and offline fits in the general shell

~~~bash
python -m experiments.matched.audit
CUDA_VISIBLE_DEVICES="" python -m experiments.matched.ridge fits
CUDA_VISIBLE_DEVICES="" python -m experiments.matched.act teacher01
~~~

The audit checks source hashes, collection totals, episode length and geometry, the course verifier, loss logs, public matches and repeated evaluation logs. If a historical file is absent, restore that archived input instead of filling it with guessed values. The optional snapshots.py contact sheets require the original full video archive. Legacy logs with only sparse views are left indeterminate for quantitative stage attribution.

### 2. Replays and matched runs in the simulator shell

~~~bash
python -m experiments.matched.sim replay replay-broader broader
python -m experiments.matched.sim replay replay-baseline baseline
python -m experiments.matched.sim matched primary baseline baseline-50 broader broader-50 mean joint centroid --batch 20
python -m experiments.matched.sim matched camera02 baseline baseline-stale baseline-10k baseline-10k-stale --batch 24 --historical
python -m experiments.matched.sim matched camera03 broader broader-stale broader-10k broader-10k-stale --batch 24 --historical
~~~

Order matters. Primary Baseline-37 captures the canonical reset images. Broader-50 captures the shared opening for the three ablations. Camera02 provides the canonical historical observation. Camera03 uses the same 24 states. The original camera02 process continued to the Broader group and stopped before completing it. Only the complete groups above enter the analysis. On the simulator host, the additional shared-launcher check uses the following command.

~~~bash
bash experiments/matched/launcher.sh broader-10k corrected-broader-10k
~~~

### 3. Process evidence and train expanded ACT in the general shell

~~~bash
python -m experiments.matched.diagnostics
CUDA_VISIBLE_DEVICES="" python -m experiments.matched.validate
python -m experiments.matched.analyse restored --historical
bash experiments/matched/train.sh broader-50
bash experiments/matched/train.sh baseline-50
~~~

The training wrapper changes only destinations in the existing training CLI and requests CUDA. As in the original, the 10k model resumes the 2k optimizer state. The training job produces new optimizer states. Public checkpoints are for inference. Run the four comparisons in the simulator shell.

~~~bash
python -m experiments.matched.sim matched newact act-broader-50-2000 act-broader-50-10000 act-baseline-50-2000 act-baseline-50-10000 --batch 20
~~~

### 4. Collect the prospective arms in the simulator shell

~~~bash
for i in 1 2 3; do
    python -m experiments.matched.sim collect "random$i"r random --batch 8 --seed "$((41000+i))" || break
    python -m experiments.matched.sim collect "targeted$i" targeted --batch 8 --seed "$((42000+i))" || break
done
~~~

The eight-slot batch size controls proposal scheduling and surplus at the last batch. Keep it fixed. The random generator chooses both cup positions uniformly subject to 11 cm separation. Targeting draws within the two least populated marginal cells with seeded tie breaking and temporary counts for the current batch. Neither arm reads test poses, test outcomes or test images. The online acceptance gate is shared. Rejected traces are saved for diagnostics and never enter the fit. If a job is interrupted, keep the partial dataset. Repeat the entire seed under a new tag and check prefix equality before using it. The stored source tags above are the ones actually used here.

### 5. Validate and fit the recorded controls in the general shell

~~~bash
set -e
for name in random1r targeted1 random2r targeted2 random3r targeted3; do
    CUDA_VISIBLE_DEVICES="" python -m experiments.matched.assemble "$name"
    python scripts/store.py ingest --dataset "datasets/matched-v1/$name-50" --stores stores/matched-v1 --task HCIS-CupStacking-BroaderPoses-SingleArm-v0
    python scripts/store.py verify --store "stores/matched-v1/$name-50" --spec my_specs/object_pose.ttl --json "outputs/matched-v1/$name/verify.json" --format text || test "$?" -eq 1
    test -s "outputs/matched-v1/$name/verify.json"
done
CUDA_VISIBLE_DEVICES="" python -m experiments.matched.ridge controls random1r targeted1 random2r targeted2 random3r targeted3
~~~

Assembly decodes videos, validates per-episode timestamps through frame indices, compares all actions to attempt traces and checks the first and last frames of both cameras in every merged episode. Episode ordering and source digests are checked. The model is fit from the verified constituent features. The analysis independently reconciles all eight marginal counts with the supplied verifier. A failed coverage check is a valid experimental outcome. In particular, Random 2 has one example in the upper-left blue cell. Do not resample until it passes.

### 6. Evaluate in the simulator shell

~~~bash
python -m experiments.matched.sim matched control-eval random1 targeted1 --batch 20
python -m experiments.matched.sim matched control-eval random2 targeted2 random3 targeted3 --batch 20
~~~

### 7. Tables, figures and PDF

The completed shared-launcher run can be audited with this command in the general shell.

~~~bash
python -c "from experiments.matched.validate import check_launcher; check_launcher('corrected-broader-10k','broader-10k')"
~~~

In the general shell, use the following commands on a fresh result tree. For a second analysis of existing traces, substitute new names such as tables-check and figures-check in the first two commands and the sensor-output directory. The checked-in report source expects the canonical names. For the optional compiler command install typst 0.15.2 in .venv-analysis as above. It refuses to replace an existing PDF.

~~~bash
arms="random1 targeted1 random2 targeted2 random3 targeted3"
python -m experiments.matched.analyse tables $arms
python -m experiments.matched.figures tables figures
.venv-sim/bin/python -m experiments.matched.verify tables
python -c "from experiments.matched.validate import check_images, check_old, ROOT; check_images(ROOT/'tables','control-eval','$arms'.split()); check_old()"
mkdir -p ../revised
.venv-analysis/bin/python -c "from pathlib import Path; import typst; open('../revised/report.pdf','xb').write(typst.compile('experiments/matched/report.typ',root=str(Path.cwd()),sys_inputs={'source-revision':'$(git rev-parse HEAD)'}))"
~~~

## Reading the measurements

Each trace-N.npy contains a batch of 20 (or 24 historical) independent slots, 1,200 post-action steps each. The 34 fields in Python slice notation are 0:8 action, 8:17 measured joints, 17:20 hand xyz, 20:23 blue xyz, 23:26 pink xyz, 26 the unaltered public success predicate, 27:31 blue quaternion and 31:34 blue linear velocity. Coordinates are environment-local metres. Replay files use time first and collection attempts have 600 steps. The two initial image arrays are stored only with the canonical reset. Each model records observed hashes, differences to canonical RGB and all checked physical reset fields. Opening files preserve each separately rendered wrist image. Mean, joint-only and centroid-only models use the same Broader-50 policy observation at step 30.

Success is any geometric hit. Time is one plus the first zero-based hit index divided by 60. Wilson intervals describe scenarios conditional on the fitted policy. Paired comparisons join unique IDs in the same order. The two-sided exact McNemar calculation doubles the smaller binomial tail with probability one half and caps it at one. With no discordance, the p-value is blank. Trials shared across pairs must not be pooled as independent. Missing inside or outside strata have no rate. Tests beyond the first random-versus-targeted first-hit contrast are exploratory and unadjusted.

Stage proxies and priority are in metrics.stages. A detected grasp requires six steps, lift three steps above 6 cm, and transport one held step within 5 cm of pink. Placement requires a geometric hit at or after the first open command following transport. A loss of height before release without transport counts as a drop. A never-closing policy is indeterminate at the contact level and is tracked separately by ever_closed. A geometric loss after both the first hit and the inferred release counts as unstable. Other unresolved traces are indeterminate. Columns prefixed official_ restrict counts to never-hit trials. The remaining counts include unstable successes. Stable requires an open gripper, width at least 70 mm and geometry throughout steps 1140–1199. This measures a one-second terminal window, not uninterrupted stability since release or contact-free equilibrium.
