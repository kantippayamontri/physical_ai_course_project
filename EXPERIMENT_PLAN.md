# Cup stacking audit and prospective experiment plan

Recorded 2026-12-12 before supplementary policy evaluation. Starting revision b3bff09e1f1ab9167ca8c8096c79cfdf0b5ffabb. Existing edits to the report, README, packaging, resources and figures belong to the original work. Leave them, the original PDF, published results and grader in place. New code goes in experiments/matched, measurements in outputs/matched-v1. Use distinct run IDs for pilots, retries and main experiments. The initial plan kept the results local. The student later authorized publication of the reproduction materials. The institutional submission stays local.

## Progress

- [x] Read the full brief including §§5–7, nine-page report, collector, verification spec, training and inference paths, historical logs, configurations and checkpoint inventory.
- [x] Recompute the report tables, audit provenance, exclusions and software versions.
- [x] Lock 100 public-distribution starts and hashes before scoring. Unit-test statistics, reset and feature paths.
- [x] P0. Check ACT processing, replay recorded actions, test training starts, teacher forcing, chunk execution and first failure. Check collection damping and initial-state mismatch.
- [x] P1. Score the four archived trajectory policies on the same scenes. Preserve state, RGB checks, time series and frames.
- [x] P2. Compare equal-budget randomized and targeted additions in a common prospectively specified collection procedure.
- [x] P3. Compare mean, joint-only, centroid-only and full models with identical alignment, fold-specific preprocessing and matched rollouts.
- [x] P4. Calculate spatial, proximity and stage diagnostics, figures, intervals and paired comparisons.
- [x] P5. After interface validation, train ACT on Broader-50 and, if feasible, Baseline-50. Evaluate 2k and 10k checkpoints. Keep all failures.
- [x] Revise the seven-part English report, verify ≤15 pages, render and inspect. Complete audit, instructions, limitations and summary.

## Decisions before seeing matched results

Primary contrast is new targeted minus random on the same 100 scenes. Original datasets compare historical policies descriptively. The historical 24 include a pilot, varying operator corrections and cell quotas. There is no saved deterministic human/AI decision rule to apply to new random episodes. Use **two fresh arms** with the same automated controller and admission checks as each other, preserving all 26 original trajectories. Keep historical Broader-50 separate. If using the course state machine for both new arms, label it explicitly and retain the same quality gate, cameras, light range, broad bounds, ≥11 cm separation and temporal alignment. Compare equal accepted counts, report attempts and selection attrition. Target underrepresented blue and pink cells based solely on original verifier counts and the previously documented lower-left pink failure. Break ties by seeded draw. Random positions are uniform subject to separation. Use collection seeds 41001 (random), 42001 (targeted), optional independent repetitions 41002/42002 and 41003/42003. Preserve rejected runs. One pair cannot estimate variability over datasets.

Freeze test seed 618203 using the public pose ranges, rejection rule, fixed robot, identity cup rotations, light, and equiprobable instruction forms. Use separate smoke/training cases for development. No selection, feature changes or fit decisions using test outcomes. Lock penalty 0.15, clipping ±3.5, 30 home steps and original 595-step alignment. Keep official hash and 20 s first-hit geometry, record any post-release persistence separately. Audit simulator initial states, observation consistency and rendering variation. Use common slots and no asynchronous resets. Training-start reconstruction may require a scripted prefix because the first five frames were skipped. Report unmeasured quantities explicitly.

Report successes, failures, Wilson 95% intervals, successful time, cell and inside/outside counts (empty denominators undefined), paired 2×2 counts, signed differences and two-sided exact binomial McNemar tests. Pair first additions by replicate, treat other contrasts as exploratory. No pooling of repeated starts as independent trials. Report separate nearest-neighbor, marginal and joint entropy, relative motion and stage proxies. Do not infer causal effects from historical policies, a small dataset correlation, or an offline loss. Retain incomplete attempts and label protocol deviations here.


## Execution notes

- The initial startup test repB01 set a long render interval before creating Isaac Sim and was stopped at startup. The timing change now happens only at individual steps. repB02 exposed random wrist heading in the scripted prefix. It remains a pilot. Replaying the saved CUDA RNG state immediately after reset recovered the recorded pre-action joints to <1e-7.
- P0 identified stale camera frames after reset. The shared launcher now requests four renders without physics advancement at reset. Supplementary matched runs explicitly refresh and validate observations. Re-test all four ACT checkpoints on their identical 24 archived starts using fresh vs archived first images. Hold the other observation times and renderer settings fixed.
- Pilot S000–019 uses seed 91657, separate from P000–099. The primary cohort uses 20 slots, with fixed assignments. Preserve the actual 1,200 post-action states even after first hit. Supplementary persistence requires the gripper to be commanded open with fingers separated, and a geometrically valid stack throughout the final 60 steps.
- P2 uses two newly collected state-machine arms, with identical course controller, sampled yaw, lights, and success/quality gate. The comparison changes the starting-position sampling rule. This avoids attributing pilot and operator effects to targeting.


- Archived reconciliation, leave-one-out checks and three exact scripted replays complete. The public left-edge stress log in the workspace is separate evidence and changes the outside-coverage limitation.
- The primary and feature cohorts completed 700 full 20-second traces. A discarded-render warning appeared late in the centroid-only group. Its policy input was the archived full-model image. All 700 measured opening images independently passed both detections.
- The first camera control attempt (camera01) stopped at a parity assertion when batched resize changed predictions. Per-environment preprocessing and course action queues now check exactly against the wrapper. Retain camera01 only as engineering evidence. Camera02 was terminated before the Broader pair finished. Camera03 uses the original camera02 reset reference, and only complete paired records enter the analysis.
- Broader-50 training completed on GPU with 2k and 10k checkpoints. Baseline-50 training is running. The five-attempt collection pilot (7351) produced a verified LeRobot episode. The main collections use the same camera and recorder with asynchronous image writing. Pilot attempts are excluded from both arms.


- All 400 expanded ACT traces finished. A 2k Broader-50 checkpoint never commanded closure. The replay and reset analysis are in ACT_DIAGNOSTICS.md.
- The first random collection was terminated (143) after four complete eight-slot batches. Retain random1 with its incomplete Parquet files and trace logs. Repeat the entire predetermined sequence as random1r, including the first 32 attempted positions, and compare the prefix before assembly. Only the fully finalized run enters the analysis. A valid attempt after filling the quota in the last batch is logged as surplus.


- P2 first pair completed on P000–099. Both additions passed the official verifier. Random 1 used 43 attempts to quota, 48 simulated. Targeted 1 used 69 and 72. The first-hit comparison is the primary one. No sampling or fitting choices changed after scoring.
- [x] P4 primary tables, eight camera controls, two expanded ACT training runs and 100-scenario traces for each expanded checkpoint. Verified the action and pose digests of the shared 26. Reconciled first-step coverage against the course verifier. The first full regression pass with five matched tests passed 159 tests.
- [x] Collect the two planned replication pairs 41002/42002 and 41003/42003. Two interrupted random collectors at seeds 41002 and 41003 stopped after 24 and 40 attempts. Retain random2 and random3 separately and check their full recorded prefixes against new random2r and random3r runs. A repeat with the same seed does not add a replicate. Use at most two simulator processes on the 4090 after contention during the cross-check.
- [x] Complete an additional launcher check. The first Broader-10k corrected launcher invocation was interrupted during the first three-slot batch. Its first image shows both cups. The paired archive reruns for all four original checkpoints were already complete.


- Checked the sampler against randomize_objects_apart, including its five-retry bound. The original generator used rejection until success. Reproducing the draw using the official cap gives byte-equivalent configuration values. 89 positions accepted on the first draw, nine on the second and two on the third. The reconstruction code now also bounds retries. No scene, test assignment or hash changed.
- Both additional random collectors completed 24 valid episodes. All archived retry prefixes, including yaw, full physics trajectories and acceptance records, agree byte for byte. Random 2 did not pass one blue marginal cell. It remains unaltered, with no top-up.


- All six 24-episode additions and merged 50-episode LeRobot datasets completed. Random sets passed 8, 7 and 8 cells. The targeted sets passed 8, 8 and 8. Exactly 144 accepted additions are used. There were 360 simulated attempts excluding interrupted duplicate prefixes. Of these, 151 passed every quality check, with seven surplus passes. The arms were fitted using the same 595-step clock and penalty. Non-passing Random 2 was retained with no further collection.
- The classifier checks loss of geometry after both the first hit and the inferred release. Tightening this diagnostic for late hits left all completed primary and camera-control trial rows byte-identical. A synthetic late-hit case is in tests/test_matched.py. Independent SciPy checks validate intervals, pair counts and exact p-values.


- The completed shared-launcher cross-check scored 3/24 with nine archived matches. See ACT_DIAGNOSTICS.md for the isolated status parsing mistake in the initial supplementary checker. The final check validates the summary against the raw log. The unmodified grader and weights matched.
- [x] Evaluated all four additional policies, with 96/98 and 96/95 first hits for the second and third random/targeted pairs. Independently verified 1,700 matched traces (2,040,000 time steps), 36 paired contrasts and the reported Wilson intervals. The 192 archival camera interventions are a separate cohort.


- [x] Final English Typst source and 15-page A4 PDF rendered and visually checked. Verified seven ordered headings and all seven original resource URLs in the PDF. Preserved the original report and ZIP. Public release of the new material is outside this authorization.

## Release checks

- [x] Preserve the course evaluator, original datasets, experiment directories and prior reports.
- [x] Publish the six merged datasets, 21 inference checkpoints and supporting evidence on Hugging Face. Pin all historical and new assets in experiments/matched/resources.json.
- [x] Download all assets without credentials. Check SHA-256 digests and recover the original 93-file inventory.
- [x] Refit all 13 trajectory policies from the released datasets and load all 21 policies with their processors.
- [x] Rebuild both sets of summary tables and the historical audit. Check the camera, replay and training diagnostics.
- [x] Run the regression suite and render the 15-page report with public resource links.

The [reproduction guide](experiments/matched/README.md) separates CPU analysis, policy refitting and new GPU runs. Publishing code and data does not submit the course assignment.
