# Audit of the archived Cup Stacking study

## Evidence boundary

The reference is the nine-page report dated 8 December. An older seven-page submission also resides under outputs/evidence. The course specification has 23 pages. This is an individual Entry Level project. Section 6.4 requires seven sections, an English PDF of at most 15 pages including references, mandatory dataset verification on at least one axis, the viewer, training and rollout evidence, discussion, contributions and accessible resources. Section 7 puts the PDF and any required video at the ZIP root. Presentation arrangements are institution-specific. The local project README records an in-person presentation.

The checkout was at b3bff09e1f1ab9167ca8c8096c79cfdf0b5ffabb with pre-existing changes to experiments/README.md, final_report.typ, package_report.py, public_resources.json and report_figures.py. None of those inputs was replaced. The grader SHA-256 is 5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf. The six pinned anonymous Hugging Face API requests returned 200, the repository commit resolved, and its raw grader was byte-identical. The original links are in experiments/public_resources.json. The expanded [release manifest](experiments/matched/resources.json) pins all resources. The local remote has a different name from the report repository. The published links use the verified report repository.

Run the historical audit in the [reproduction guide](experiments/matched/README.md) to reconstruct the archived counts. The tables below refer to the supplied PDF. The machine-readable sources are in outputs/matched-v1/audit, fits and diagnostics. The original hash inventory covers 93 data, metadata, checkpoint, processor and evaluation files. The course and report PDF hashes are in initial.sha256.

## Numeric reconciliation

| Report locus | Source and recomputed facts |
|---|---|
| pp. 1–2, Tables 1–2 | Collection log successes were 37/48 at 1701, 21/33 at 1702 and 5/9 at 1703. Broader's progress denominators of 48 and 15 were requested counts. The captured jobs were interrupted after 33 and 9. Repeated console logs are duplicates. |
| p. 1, Table 1 | Baseline 22,015 frames, Broader 15,470. The public geometry occurred at least once in 37/37 and 26/26. End frames were 37/37 and 25/26. Broader episode 16 slipped. The scripted success check alone only compares x and y. |
| p. 2, Table 2 | Baseline-50 has 37 scripted and 13 keyboard-assisted episodes (74%, 26%), 34,933 frames and 50 final hits. Broader-50 has 26 and 24 (52%, 48%), 42,822 frames and 49 final hits. Both contain 50 episodes that hit at least once. These are nested collections with 100 distinct entries across the two final sets. |
| p. 2, selection | The 41 new attempts are 13/15 and 23/26 accepted. A separate pilot supplies Broader's 24th addition. All original sequence digests agree with sources.csv. The raw records in attempts.csv and method.md exclude practice and the pilot. No evidence establishes how many unlogged practice actions occurred. |
| p. 3, Fig. 3 | Two 640 × 480 RGB feeds, nine measured joints and eight actions, 60 Hz control and recording, 30 Hz camera update. The 595 scripted steps exclude five initial actions. Longest augmented episodes were 1,384 and 1,712. The gripper alignment anchors were 0, 235, 515 and 594. |
| p. 3, training | LeRobot ACT, ImageNet ResNet-18, Transformer width 256, four heads, FFN 1,024, three encoder and one decoder layers, dropout 0.1, no VAE. Horizon 60, queue 24. Seed 17, batch 12, AdamW at 1e-4 and backbone 3e-5, decay 1e-4, six workers, no AMP, no W&B. The recorded Baseline jobs used GPU and Broader used CPU. Each 10k run resumed at update 2k. |
| p. 4, Fig. 4 | For LL, LR, UL, UR, blue counts are [0,1,0,36], [5,5,4,36], [4,8,1,11], [12,12,12,12]. Pink counts are [8,23,3,3], [11,30,5,4], [1,11,7,7], [12,12,13,13]. Pass counts are 5, 8, 6, 8 out of 8. The two inherited blue outliers are retained. |
| p. 5, Table 3 | See the complete reconstruction below. Wilson intervals for new runs are in the analysis tables. The archived improvements were 1/24 and 5/24 or 4.17 and 20.83 percentage points. |
| p. 6, Fig. 5 and Table 4 | All 80 + 320 loss reports per dataset were read. Initial, 2k, 10k loss values were .696, .086, .045 and .716, .089, .049. All four original checkpoints had zero hits. Baseline had 4 inside and 20 outside each time, Broader 12 and 12. |
| p. 6, Table 5 | Mean vs ridge arm MAE in radians was .031327 vs .005178, .056602 vs .035662, .060407 vs .010911 and .101054 vs .058528 in the order above. Re-extracted features, refitted all folds, matched all four saved parameter tensors and their bounds to tolerance. Both cups detected in every opening frame. |
| p. 6, transfer | The eight-index transfer check was rerun independently. It reproduced all four stored metrics including Broader-10k 296/296 signs and .010196 rad on Baseline. The 296 are repeated frame samples in 37 episodes, not 296 independent trials. |
| pp. 7–8, Figs. 6–7 | Trial 0 shares blue (8.923, 6.382) and pink (9.198, 6.406) across the 50-demo runs. The timeout and hit agree with the logs and screenshots. Broader trial 8 has pink (9.018, 6.443), and the lower-left count rose from 1 to 12. One example cannot establish a mechanism. Collection intensity range 4,500–5,500 differed from public 2,500–8,000. |
| pp. 8–9 | Authorship, 100% student responsibility, the timing of the budget choice and the operator's intentions are author statements. Logs corroborate the named tools, model and dataset revisions, machine and results. They cannot independently prove intentions or work percentages. |

### Archived trajectory rollout reconciliation

Every row used three environments with a 20-second timeout. The public criterion checks each horizontal component ≤2 cm and vertical difference in [8,10] cm on the first qualifying step. It does not require release or persistence.

| Checkpoint and seed | Overall | Inside | Outside |
|---|---:|---:|---:|
| Baseline-37, 42 | 5/24 | 1/5 | 4/19 |
| Baseline-50, 42 | 6/24 | 6/24 | — |
| Broader-26, 42 | 19/24 | 9/10 | 10/14 |
| Broader-26 repeat, 42 | 20/24 | 11/12 | 9/12 |
| Broader-50, 42 | 24/24 | 24/24 | — |
| Broader-50, 43 | 24/24 | 24/24 | — |
| Broader-50 fresh checkout, 42 | 22/24 | 22/24 | — |

The grader repeat failed on trials 7 and 12. There were 15 exact Baseline matches (4 then 5 successes), 6 exact Broader matches (6 then 6), and 12 original vs fresh Broader-50 matches (both 12). The first two Broader-26 runs shared 18 starts with 14 successes apiece. Pairing used both 3D poses, lighting and instruction. Replicated copies in experiments/rollouts are not extra data.

**Material omission.** A separate existing custom left-edge test at seed 44 scored 13/24 outside blue coverage. The report's general statement that no outside-coverage result exists is too broad for this workspace. The 13/24 should be described separately. It used another reset file, SHA prefix 0aec0dc. The public runs still contain zero outside starts for Broader-50. There is no private-test result.

## Threats and findings

1. The official rollout loop is synchronous by round, but the environment manager auto-resets completed slots while peers continue. Additional draws advance future starts. The matched study disables auto-reset and calls the unmodified success function at all 1,200 steps. Noise in the renderer prevents pixel-identical independent captures. See ACT_DIAGNOSTICS.md and the protocol.
2. The original rollout returned stale camera observations at reset. The original RGB images at the start of the first batch show the wrong wrist viewpoint. Later starts resemble previous end frames. The launcher's reset now requests four extra renders. The supplied grader code and thresholds are untouched.
3. State-machine data change damping from 4 to 10 on the arm and 100 to 10 on the fingers. They randomize wrist yaw in ±0.15 rad. Five startup actions are absent. These create real distribution differences. Absolute arm targets and gripper signs are consistent. State belongs to the pre-action observation, recorded cup positions to the resulting physics state.
4. No privileged positions, lighting metadata or success flags enter ACT or ridge action prediction. The collector, reset writer, verifier, diagnostics and grader can read them. Ridge consumes only RGB-derived centroids and measured joint 7. ACT image keys are front and wrist, in that order. Its task text is unused. No frozen test vector of four horizontal coordinates matched a training start within one micrometre in Euclidean distance. All fresh test cases were frozen before supplementary scoring.
5. The historical baseline and broader comparison changes original support, method mixture, operator corrections, trajectory alignment and episode count. Equal final counts do not remove those confounders. The saved terminal interface includes custom neutral hold, IK and waypoint assistance. Section 5.4.2 describes manual keyboard operation by a human. A conservative accounting is scripted course recordings plus self-implemented, AI-operated keyboard assistance. The archived 0% custom figure describes the device and obscures the operator's role.
6. A verified square measures marginal sample counts only. It does not measure joint support, uniform density, grasp accuracy, or a stable release. A single cell threshold is insufficient for a causal claim.
7. The historical ridge penalty, settle duration and feature choice have no archived comparative search establishing optimality. The supplement fixes them before evaluation. Training examples, model choice and failure analysis used earlier public feedback, so the original public score is exploratory. The matched study has a separate seed.


## Supplementary integrity and file scope

- The official success function and Object Poses specification retain the before-run SHA-256 digests. The launcher change is limited to requesting four reset rerenders before creating the environment. The automated source check is in tests/test_rollout_wiring.py. The Makefile now includes tests/test_matched.py. The existing launcher has 33 Ruff diagnostics (E402 and F401). A comparison using the same Ruff binary found identical diagnostic type and message counts on HEAD and the working file.
- The matched sampler uses the public pair rejection rule and the official five-retry limit. Replaying the RNG stream required 0, 1 and 2 retries for 89, 9 and 2 starts respectively. The maximum was below the cap. All 100 starts were frozen before scoring, including the stream for instruction variants. Rendered RGB differs between launches. The exact state assertions and observation storage policy are in matched.initial and are described in experiments/matched/README.md.
- All three interrupted random collections have a complete deterministic restart using the same seed. Authoritative source tags have an r suffix. For each, the initial attempt records and all saved state and yaw arrays from the partial job matched the restarted prefix byte for byte. The archived partial runs are infrastructure records. Their accepted episodes do not add to the analysis denominator.
- The ACT camera test uses the canonical first observation on the archived 24 physical starts. The unmodified course grader remains authoritative. Sparse archived images and two presentation videos were inspected separately. Archived Broader-26 misses include examples with no visible pickup (7, 20) and a cup carried near pink but tipped (8, 10, 12). Those views cannot establish a six-step grasp or the timing of a release. The 151 timeout rows collected from legacy evidence folders are uncensored records with limited telemetry, including repeated and stress runs. They remain indeterminate for quantitative stage attribution. No extrapolation of these labels was used for the 100-start results.
- All new collection arms use identical scripted timing, segmentation, alignment, penalty and 24 accepted examples. Lighting, wrist yaw and positions are re-sampled by seed. Attempt counts, successful position distributions and motion diversity remain outcomes of the collection policy. The design estimates performance at equal **accepted** sample count under this implementation. It does not match effort or identify the effect of human-directed corrections.


### Render timing and validation limits

The RTX synthetic-data plugin logged one discarded-frame notice in the original seven-policy matched group and eight across the six completed collectors (1, 0, 0, 2, 1 and 4 in random/targeted pair order). The first occurred in the centroid ablation, which consumed the exact saved Broader-50 image. All 700 separately measured opening images passed colour detection. The smallest absolute pixel-to-pose correlation across the four coordinates and seven groups was .99959. All accepted recordings passed the video decode, action, object-position, boundary and feature checks. These checks cannot rule out a repeated intermediate image. Temporal pixel identity across hardware is not claimed.

The stage classifier treats command sign as a proxy for intended closure. It requires six consecutive near-hand steps with partial finger separation before crediting grasp, three qualifying elevated steps for lift and a raised cup within 5 cm of pink during transport. A later geometric loss after opening counts as unstable. A late hit with too few terminal frames and no observed loss is indeterminate. No failure reclassification changes any first-hit outcome.

## Independent release check

The six extensions were released as merged LeRobot datasets, preserving the shared Broader-26 prefix. I decoded the ten downloaded datasets and compared opening features, measured home joints, aligned actions and pose metadata to their saved fit inputs. The arrays matched exactly. All 13 trajectory fits reproduced their evaluated tensors within absolute tolerance 1e-6 and relative tolerance 1e-5. I loaded each of the 21 downloaded policies and both processors on CPU and checked the action shape and finiteness. This exercises loading and inference only.

The release reproduces all 93 historical digests. Its status and loss logs retain the tokens consumed by the audit, with unrelated workstation output removed. Verification records use project-relative paths. The replay table predates the matched trial field ever_closed. Reconstructing it initially added that one column without changing any shared value. The replay writer now preserves the original columns. The matched trial table still includes ever_closed. A repeat check matched the archived CSVs byte for byte.
