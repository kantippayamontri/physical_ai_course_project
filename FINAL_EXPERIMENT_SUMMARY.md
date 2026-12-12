# What the matched Cup Stacking study establishes

**The primary comparison did not show a first-hit advantage for targeted collection.** Starting from the same Broader-26 episodes, the first random extension achieved 96/100 (95% Wilson 90.2–98.4%) and the first targeted extension achieved 94/100 (87.5–97.2%). On the same scenarios, 91 succeeded under both policies, three improved with targeting, five regressed and one failed for both. Targeted minus random was −2 percentage points, exact two-sided McNemar p = .727. This is not an equivalence test.

## Equal-budget experiment

Every extension combines the same 26 Broader episodes with 24 newly accepted scripted recordings. Position sampling changes between arms. The controller, quality gate, alignment, regression penalty and evaluation set are fixed. The historical Broader-50 includes an assisted pilot and corrections. Its 24 additions have no reproducible random-arm counterpart. I therefore kept it as a historical reference and collected fresh arms for the controlled question. Both arms are guided by the same previously selected task and grid. Only the targeted arm prioritizes underrepresented cells.

| Pair | Random hits / sustained | Targeted hits / sustained | Both hit | Gained | Lost | Neither | Difference | Exact p |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 41001 / 42001 | 96 / 58 | 94 / 61 | 91 | 3 | 5 | 1 | −2 pp | .727 |
| 41002 / 42002 | 96 / 65 | 98 / 62 | 95 | 3 | 1 | 1 | +2 pp | .625 |
| 41003 / 42003 | 96 / 59 | 95 / 61 | 94 | 1 | 2 | 3 | −1 pp | 1.000 |

The two counts for each strategy are measured independently out of 100. Pairing and p-values above concern first hits. The paired table in tables/pairs.csv also includes the sustained endpoint.

The first pair crossed the acceptance threshold after 43 random and 69 targeted attempts. Batches were allowed to finish. Quota surplus is not counted as a quality rejection. All attempted poses, qualification tests and exclusions are in tables/attempts.csv. Repeated collection uses different random seeds, including for yaw and lighting. Pair numbers specify comparisons, not identical demonstrations. The same 100 scenarios recur across arms and cannot be counted as independent extra draws.

**Seed variability.** Random hit counts averaged 96.0 (sample SD 0.0). Targeted counts averaged 95.7 (SD 2.1). Sustained counts averaged 60.7 (SD 3.8) and 61.3 (SD 0.6) respectively. The three random policies had different checkpoint digests and different misses. All six placed incorrectly on P007, despite six to eight training examples in that cell pair. Targeting increased joint entropy in all three pairs but had no consistent outcome advantage. The three replicates provide limited information about training-set variability.

**Collection cost.** The random arms reached quota at 43, 47 and 44 attempts, the targeted arms at 69, 64 and 80. Across all completed batches, 77/144 random and 74/216 targeted attempts qualified. Five random and two targeted surplus passes were excluded. The upper-left blue cell accounted for 131/216 targeted attempts with 23 passes, compared with 6/33 passes there under random draws. The adaptive rule kept returning to a difficult region. Random 2 scored 76/79 inside and 20/21 outside the passing cells despite its 7/8 verification. Passing the eighth check was unnecessary for those particular successes.

The first targeted arm increased joint occupancy from 13 to 15 of 16 and normalized joint entropy from .840 to .927. Mean nearest-training distance barely changed (5.03 vs 5.07 cm). Random 1 hit on all 13 starts whose cell pairs were absent in its training set. Coarse cell occupancy can improve while the continuous distance to examples and first-hit performance remain nearly unchanged. Broader-26 was already at 94/100, limiting headroom. The first targeted arm traded one fewer lift failure for three more placement failures. Its sustained endpoint had 39 shared successes, 22 gains, 19 losses and 20 shared failures, a +3 point difference (p = .755).

## Historical and matched evidence

| Original policy | Original public, seed 42 | New first hits (Wilson 95%) | Sustained at 20 s | Verified | Joint entropy |
|---|---:|---:|---:|---:|---:|
| Baseline-37 | 5/24 | 31/100 (22.8–40.6%) | 12/100 | 5/8 | .413 |
| Baseline-50 | 6/24 | 25/100 (17.5–34.3%) | 10/100 | 8/8 | .685 |
| Broader-26 | 19/24 | 94/100 (87.5–97.2%) | 57/100 | 6/8 | .761 |
| Broader-50 | 24/24 | 96/100 (90.2–98.4%) | 65/100 | 8/8 | .897 |

The public seed-43 score of 24/24 and fresh-checkout score of 22/24 are preserved. The same seed had only six shared Broader before/after configurations because early finishes triggered extra resets. On the 100 matched starts the historical Baseline change was −6 points (5 gains, 11 losses, p = .210) and the Broader change +2 points (4 gains, 2 losses, p = .688). These descriptive comparisons do not isolate targeting.

- **A coverage pass was insufficient.** Both historical 50-episode sets passed 8/8. They differed by 71 points on the same starts. Baseline-50 placed 22 records in a single joint cell, had no hits across the farthest half of its starts, and its failures averaged 7.89 cm from training versus 3.44 cm on successes. Broader-50 spread its examples more evenly. With only four failures its distance trend is uncertain. Method mixture, support and corrections also differed. The archived 13/24 blue-left stress result uses a separate sampler.
- **Vision mattered for the ridge policy.** The mean and joint-only models each scored 0/100. Centroids alone and the full model hit on the same 96/100. Joint 7 reduced fold-specific arm MAE from .06241 to .05853 rad but had no observed incremental first-hit benefit. Its settled value was constant across starts. Aligned gripper accuracy was 99.80% in all four variants.
- **The first-hit rule permits a transient success.** In 95/96 Broader-50 hits the first qualifying step still had a close command. Only 65/100 held geometry with an open gripper throughout the final second. The supplied grade is unchanged. Grasp, lift, transport and placement are kinematic proxies, not measured contacts.
- **ACT had a real reset defect and additional difficulties.** Archived images were stale. The shared launcher now requests at least four reset renders. On the original 24 starts, swapping the archived first image pair for fresh observations changed Broader-26 at 10k from 1/24 to 2/24. The other three remained at zero. All four official archived scores remain 0/24. The additional corrected three-slot Broader-26 10k run achieved 3/24 with only nine exact historical matches. Only this checkpoint was also repeated through the full launcher. The four controlled replays used identical archived starts. The initial auxiliary summary parser used the wrong success string. It was corrected and checked against the raw episode statuses and the launcher's summary.
- **Low training loss did not imply reliable control.** All three reconstructed scripted trajectories replayed exactly. ACT at 2k missed all three grasps with collector dynamics. At 10k it hit twice with collection damping and three times with default damping. On Broader episode 0 at 10k, teacher-forced vs autonomous command MAE was .00864 vs .07434 rad. Expanded ACT on Baseline-50 yielded 5/100 at 2k and 7/100 at 10k, and on Broader-50 0/100 and 8/100. Longer training helped some cases. The study cannot isolate exposure shift, timing, rendering and accumulated errors or establish a universal architecture ranking.

## Integrity, changes and reproducibility

[Experiment plan](EXPERIMENT_PLAN.md) · [Original evidence audit](EXPERIMENT_AUDIT.md) · [ACT diagnostics](ACT_DIAGNOSTICS.md) · [Reproduction commands](experiments/matched/README.md) · [Frozen starts](experiments/matched/scenarios.json) · [Report source](experiments/matched/report.typ) · [Public release manifest](experiments/matched/resources.json)

- The 100 configurations were frozen before scoring. No additions, attributes or hyperparameters were selected against them. Every model used the same slot assignments and verified physical reset. Independent RTX images are not bit-identical. ACT received a common cached first observation. Trajectory models used the wrist view after their respective home commands, and all feature ablations shared the same Broader-50 image. The matched evaluation uses a reduced rendering schedule, lockstep batches and full 20-second traces. These results are supplementary.
- [Download the tables and plots](https://huggingface.co/datasets/kantipTH/physical-ai26-cup-matched-evidence/resolve/d44bea2dd2c6da4968682e3d7a8d60d57154d657/report.zip). Under outputs/matched-v1, tables contains the trial rows, intervals, failures, paired tests, regional counts, coverage, ablations and collection budgets. The figures directory includes plotted values and environment.json records software versions.
- [All datasets and revisions](experiments/matched/resources.json) · [Checkpoints and processors](https://huggingface.co/kantipTH/physical-ai26-cup-matched-checkpoints/tree/21e8ffcc452e287f725c78b1cc938ec4cfbbcb09) · [Per-step evidence](https://huggingface.co/datasets/kantipTH/physical-ai26-cup-matched-evidence/tree/d44bea2dd2c6da4968682e3d7a8d60d57154d657). Both camera streams were decoded and checked against inputs at every episode boundary. Interrupted records remain separate. Restarts reproduced all three random prefixes byte for byte.
- An independent checker reproduced every geometric decision in 1,700 traces, totaling 2,040,000 steps, and checked all 36 paired contrasts and Wilson intervals against SciPy. An additional 192 historical image-control traces are separate. The original course PDF, original report, public evaluator, verifier specification and 93 historical file hashes still match. The regression suite passed 160 tests. Ruff passed on the added modules and tests. The existing rollout file retained its 33 previous import diagnostics, with no new ones.
- RTX reported discarded frames during collection and one ablation. All recorded videos decoded to the expected counts and all fitted and measured openings passed both detections. Intermediate frame repetition cannot be excluded. Classified stage counts require telemetry. The old logs have sparse images, so unresolved legacy failures stay indeterminate. All failures in the matched comparison remain in the denominators. Interrupted processes, engineering pilots and repeats are identified in the plan.

## Course readiness

| Requirement | Status |
|---|---|
| Entry Level task, demonstration collection, training, verification, evaluation feedback and iteration | Covered. Advanced Level was not attempted. |
| Object Poses, cell rationale, coverage figures and inside/outside comparison | Covered. Both historical final sets pass. Random 2 intentionally retains a failed check. No outside test was available for any complete 8/8 set under the public sampler. |
| Viewer, training curves, rollout screenshots, protocol, failures and discussion | Included. The report states the official success rule and distinguishes the extra endpoint. |
| Single English PDF, seven ordered sections, at most 15 pages | Checked against the rendered PDF. The original report is preserved. |
| Work distribution and AI disclosure | The individual student retains 100% responsibility. AI operation, experiments, analysis and writing assistance are disclosed. Assisted additions are categorized as custom keyboard-assisted collection. Only the course staff can settle the rubric interpretation. |
| Public resources | All ten training datasets, both the original best public policy and the strongest supplementary policy, all other evaluated checkpoints and the evidence archives are public. The report links to the GitHub reproduction guide and immutable Hub revisions. |
| Institutional submission | The course ZIP stays local. The student is responsible for submission and the in-person presentation. Timing, presentation quality and the final grade have not been assessed. |

## Reproduction outcome

An anonymous download restored the measured data and policies. Refitting from all ten published datasets reproduced the inputs exactly and all 13 trajectory checkpoints within the documented tolerance. All 21 policies loaded with their processors. Reanalysis matched the 14 matched CSV files, the nine camera-control tables and the historical audit. The CPU workflow verifies saved trials. It cannot guarantee that a new GPU simulation will reproduce each RGB frame or the same score.

The public-resource requirement is addressed. Full course compliance still depends on institutional submission, presentation and the staff interpretation of assisted collection.
