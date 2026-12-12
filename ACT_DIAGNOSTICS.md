# ACT diagnosis on Cup Stacking

**Finding.** There was a real reset-image defect. Repairing it alone recovered very little performance. On known starts the 2k policies often closed too late or never reopened. The 10k policies could sometimes execute the task but diverged from the demonstration early. Additional training helped on some data, with weak transfer to randomized starts. None of these tests identifies a unique cause.

## Interface checks

- **Control and time.** Isaac Sim 5.1.0, Isaac Lab 2.3.2, LeRobot 0.4.4. The simulation, recording and action rate are 60 Hz with decimation 1. RGB updates are 30 Hz. The state is nine joint positions in the simulator's asserted Franka order, arm 1–7 then fingers 1–2. The output is seven absolute joint targets in radians (no default offset) and one gripper command. Negative closes, positive opens. The sign is compared separately from arm MAE. Recorded robot state precedes the action. Recorded cup poses follow the step.
- **Pixels and processors.** Front then wrist, RGB 640 × 480, 3 × 120 × 160 bilinear with align_corners disabled. The wrapper resizes bytes before division by 255. Training resizes float frames. Substituting the training resize changed predicted arm targets by 0.000069–0.000131 rad MAE on the three episodes. Processor tensors for visual channels use ImageNet statistics. The state and action use dataset mean and standard deviation. In act.py, explicit per-key normalization matches the preprocessor, and standardized reference targets round-trip through the saved postprocessor. The course compatibility loader runs on temporary copies to avoid editing checkpoint configs.
- **Time and independence.** Each network query predicts 60 actions. Execute 24 entries, then query again at 0.4 s intervals. No temporal ensembling. A direct queue test checks 24 outputs against the chunk, empty at exhaustion, 23 after one new query and zero after reset. Single-item versus batched predictions differed by about 1e-6 or less. The simulator uses per-slot image transforms and synchronous batches, verifies a chunk against the actual course wrapper, and resets all queues at every batch boundary. No trials are reused within a batch. Up to four graphics renders precede queries in accelerated rollouts. The course loop renders more often. That changes the rendering history.
- **Weights and validation.** The CPU transfer check reloads archived models and processors, validates the input keys and horizon and reproduces all four stored action and sign results to 1e-6 rad. Each matched run records its weights path, SHA-256 and batch size. Archived architecture, optimizer, updates and hardware are recorded in EXPERIMENT_AUDIT.md. Seed 17 and the same 2k → 10k schedule were used for both new GPU runs. The original Broader training used CPU. These checks found no axis swap, missing inverse transform, relative-command error or cross-episode action reuse.

## Reset images and paired repair

The archive contains an initial wrist view of the wrong scene and later views resembling the previous end frame in the same environment. Over 4 checkpoints × 21 subsequent starts the average absolute byte differences against the preceding final frame were 2.13 wrist and 0.44 front. Against frame 240 they were 14.60 and 3.87. These are similarity tests, not a latency estimate. See diagnostics/camera.csv and figures/reset.png for the image evidence.

The shared launcher now requests at least four renders on reset without integrating physics. The supplementary runner explicitly forwards, renders and updates both cameras. It records the actual reset tensors and supplies the same verified reference RGB to all policies to remove independent render noise. On the original 24 ACT starts, the control uses the archived front and wrist images at query zero only. All subsequent observations come from the evolving simulator. The two conditions run to the same 20 s limit. The root-state and lighting checks precede substitution and no state is reset between action chunks.

| Original checkpoint | Archived official | Archived query zero, replay | Refreshed query zero, replay |
|---|---:|---:|---:|
| Baseline-37, 2k | 0/24 | 0/24 | 0/24 |
| Baseline-37, 10k | 0/24 | 0/24 | 0/24 |
| Broader-26, 2k | 0/24 | 0/24 | 0/24 |
| Broader-26, 10k | 0/24 | 1/24 | 2/24 |

For the last row there was one joint hit, one gain, zero losses and 22 joint misses (two-sided exact McNemar p = 1). The replay with the archived initial image did not exactly reproduce the original score. The original loop uses auto-resets and a different rendering history. Neither the additional hit nor the defect accounts for the general failure. See restored/{summary,pairs,trials}.csv and figures/reset-failures.png for all comparisons. The earlier camera-results folder contains the initial analysis of the same observations.

## Reconstructing training starts

I used the first successful scripted episodes identifiable from the original three-slot collections. Baseline seed 1701 supplied episodes 0 and 1 from slots 0 and 2. Broader seed 1702 supplied episode 0 from slot 1. These are three diagnostic cases selected for reconstructibility. They cannot estimate generalization. Recreate reset state, restore the CUDA random stream for the wrist-yaw draw and execute the five unrecorded startup actions. Collection changes arm damping 4 → 10 and finger damping 100 → 10. With collection dynamics and the 595 saved commands, all 594 next-state joint comparisons and all 595 post-step cup-position comparisons in each episode had maximum absolute error zero at recorded precision.

| Mode | Recorded actions | ACT 2k | ACT 10k |
|---|---:|---:|---:|
| Prefix, collection damping | 3/3 | 0/3 | 2/3 |
| Prefix, default damping for scored actions | 3/3 | 0/3 | 3/3 |
| Default from reset, no prefix | — | 0/3 | 3/3 |

Counts are first geometric hits. The three scripted sequences end at frame 594. The far shorter clip length in the demonstrations means that an opening at index 597 can occur only in the autonomous data. ACT continues to 20 seconds including the prefix. Persistence over the final second therefore has different time horizons in these diagnostics. Changing damping shifts timing and outcomes but did not prevent recorded actions from succeeding. No branch uses recorded states to control the robot after ACT takes over.

## Offline versus autonomous actions

At every 24th demonstration index, query the original checkpoint with the recorded nine joints and two decoded images, concatenate the first 24 predictions and truncate to 595. Compare with the first 595 ACT commands with collection damping and real feedback. MAE is over 595 × 7 joint targets in radians. The final two columns show the first closing and opening indices relative to the recorded segment. Scripted references change at 235 and 515.

| Data, episode, updates | Teacher MAE | Closed MAE | Sign accuracy teacher / closed | Teacher transitions | Closed transitions |
|---|---:|---:|---:|---|---|
| Baseline 0, 2k | .00854 | .05054 | 99.0% / 85.9% | 237, 519 | 239, no opening |
| Baseline 1, 2k | .00829 | .04376 | 98.8% / 85.7% | 240, 517 | 240, no opening |
| Broader 0, 2k | .02070 | .11140 | 99.3% / 79.8% | 235, 519 | 275, no opening |
| Baseline 0, 10k | .00467 | .01706 | 99.8% / 97.6% | 234, 515 | 240, 506 |
| Baseline 1, 10k | .00492 | .02918 | 99.8% / 91.4% | 235, 514 | 244, 551, 552, 558 |
| Broader 0, 10k | .00864 | .07434 | 99.3% / 84.2% | 237, 517 | 249, 597 |

On Broader episode 0 at 10k, MAE at approach was .01004 teacher-forced and .03603 autonomous. During descent it was .00577 and .05051. Gripper sign agreement in the 20-frame grasp window fell from 90% to 30%. The first failed manipulation stage in all three prefixed 2k attempts was grasp. At 10k one missed placement remained. Timing drift also contributes to index-aligned error. Codec differences, rendered light, changed state and accumulated feedback error are not separately identified. See diagnostics/{segments,replay}.csv, teacher01/teacher.csv, figures/act-trace.png and figures/act-all-joints.png.

## Expanded training and transfer

| Dataset, updates | Ever closed | Grasp proxy | Lift | Transport | Geometry, Wilson 95% | Sustained |
|---|---:|---:|---:|---:|---:|---:|
| Baseline-50, 2k | 58 | 41 | 29 | 21 | 5 (2.2–11.2%) | 1 |
| Baseline-50, 10k | 69 | 47 | 27 | 17 | 7 (3.4–13.7%) | 3 |
| Broader-50, 2k | 0 | 0 | 0 | 0 | 0 (0–3.7%) | 0 |
| Broader-50, 10k | 81 | 46 | 17 | 16 | 8 (4.1–15.0%) | 2 |

Each row uses all 100 frozen starts. Baseline gained five hits and lost three (p = .727). Broader gained eight and lost none (p = .00781). These are exploratory comparisons on one training seed. At 2k Broader-50 never commanded closure. Such trials count as indeterminate in the failure taxonomy, with an identifiable command-level failure before grasp. At 10k the largest specific Broader failure was missed grasp, followed by failed lift. The observed gain with longer training does not establish that increasing updates alone will close the gap. A separate follow-up could randomize renderer, dynamics and feedback interventions on training-distribution starts using a new development set.


## Shared-launcher cross-check

A separate completion of the patched three-slot launcher on archived Broader-26 at 10k, public seed 42, gave **3/24**. Zero-based episodes 6, 16 and 23 succeeded. All 24 initial wrist views had both detections. The absolute correlations with the corresponding actual xy coordinates were at least .9996. The configuration and weight hash matched the archived checkpoint. Only nine exact starts remained shared with the old run after early finishes. This result therefore cannot be used as the effect size of the repair. Matched effects come from the historical image intervention above.

The first launch attempt was interrupted and remains under launcher-broader-10k. The completed log and snapshots are in corrected-broader-10k. A first draft of the extra image checker looked for the string “success” while the log uses “succeeded”. It reported a spurious zero, caught by comparing to the launcher’s final line. The retained first_frames-status-pilot.csv and corrected-check.log are invalid for scoring. The repaired check asserts the two valid labels and requires the summed hits to match the launcher's summary. Use first_frames.csv and validated-launcher.log. This parsing issue was isolated to the new cross-check. The original audit already used “succeeded”, and matched outcomes are computed from simulator geometry.
