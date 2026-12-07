# Cup Stacking keyboard collection design

Kan chose to target the missing starting positions so the expanded baseline passes all eight pose checks. The goal is two separate local LeRobot v3 datasets of exactly 50 successful demonstrations each.

| Output | Eligible recordings on December 8, 2026 | New keyboard successes |
| --- | --- | ---: |
| `cup-baseline-50` | 37 state-machine episodes from `cup-baseline` | 13 |
| `cup-broader-50` | 26 state-machine episodes from `cup-broader` and one verified keyboard episode from `cup-teleop-targeted-01` | 23 |

## Approaches

Keeping the original baseline reset would preserve its sampling distribution, but its blue-cup x range starts at 8.90 m. Two missing squares lie to the left of that line. The selected approach changes the blue-cup reset for the 13 new baseline episodes and preserves the original 37 as the historical baseline. The added broader episodes will use the broader task and favor less frequently sampled positions.

## Collection and acceptance

Use an operator to move the simulated Franka through the course keyboard interface. The proposed operator is Codex using the terminal keyboard adapter and simulator pose feedback, as in the saved pilot. Record who drove each episode. Save each new attempt separately and retain successful stacks after release, withdrawal, and settling. Exclude practice recordings. Use the existing broader pilot once.

For each final dataset, the public stacking geometry must have been reached in all 50 episodes. Every new episode must also finish stacked. The original broader episode 16 reached the geometry and later slipped. Preserve that observation when reporting final-frame counts.

Verify each final dataset independently against `my_specs/object_pose.ttl`. Passing requires at least two recorded starts in each of the four blue and four pink squares. Save the coverage findings, camera checks, and episode provenance locally. The existing policy results belong to the original 37- and 26-episode datasets. Training on the expanded datasets is a separate experiment.
