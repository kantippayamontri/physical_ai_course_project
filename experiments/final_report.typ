#set document(title: "Learning to stack cups from evaluation feedback", author: "Kan Tippayamontri")
#set page(paper: "a4", margin: (left: 19mm, right: 19mm, top: 17mm, bottom: 19mm),
  footer: context [
    #set text(size: 8.5pt, fill: rgb("#516672"))
    Kan Tippayamontri · m1461023 #h(1fr) Cup Stacking · #counter(page).display()
  ])
#set text(font: "Liberation Sans", size: 10.5pt, fill: rgb("#192e38"))
#set par(leading: 0.52em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => block(above: 13pt, below: 5pt)[
  #text(size: 16pt, weight: "bold", fill: rgb("#145856"))[#counter(heading).display() #it.body]
]
#set table(stroke: 0.45pt + rgb("#ced7d8"), inset: (x: 5pt, y: 5pt))
#let cap(body) = block(above: 3pt, below: 8pt, text(size: 9pt, fill: rgb("#384f5a"), body))
#let sub(body) = block(above: 8pt, below: 2pt, text(size: 11pt, weight: "bold", body))
#let evid(run, file) = "/outputs/evidence/" + run + "/" + file
#let meta(run) = json("/datasets/m1461023/cup-" + run + "/meta/info.json")
#let quality(run) = csv(evid(run, "demo-quality.csv"), row-type: dictionary)
#let coverage(run) = json(evid(run, "verify.json")).checks.first().axes.first().coverage
#let counts(run, name) = coverage(run).find(o => o.object_name == name).counts.map(row => row.map(str).join(", ")).join(" / ")
#let met(run) = coverage(run).map(o => o.counts.flatten().filter(n => n >= o.min_episodes_per_cell).len()).sum()
#let strict(run, key) = quality(run).filter(row => row.at(key) == "1").len()
#let data-row(run, label, attempts) = ([#label], [#attempts], [#meta(run).total_episodes], [#meta(run).total_frames], [#strict(run, "graded_pose_seen")], [#strict(run, "graded_final_pose")])
#let heatmap(run, cup) = image("/stores/cup-" + run + "/figures/object_pose__" + cup + "_cup.png", width: 100%)
#let frame(run, name) = image(evid(run, "snapshots/" + name + ".png"), width: 100%)
#let comparison(run) = json(evid(run, "compare.json")).comparisons.first()
#let rate(n, d) = if d == 0 { [— (0 trials)] } else { [#n/#d (#calc.round(100 * n / d, digits: 1)%)] }
#let eval-row(p) = {
  let c = comparison(p.at(0))
  ([#p.at(2)], rate(c.successes, c.runs), rate(c.successes_in_distribution, c.runs_in_distribution), rate(c.successes - c.successes_in_distribution, c.runs - c.runs_in_distribution))
}
#let revisions = json("/outputs/evidence/revisions.json")
#let losses = json("/outputs/evidence/loss-summary.json")
#let transfer = json("/outputs/evidence/act-transfer.json")
#let policies = (("baseline", "baseline-act", "Original ACT · 2k"), ("broader", "broader-act", "Broader ACT · 2k"), ("baseline-10k", "baseline-10k-act", "Original ACT · 10k"), ("broader-10k", "broader-10k-act", "Broader ACT · 10k"), ("baseline-trajectory", "baseline-trajectory", "Original regression"), ("broader-trajectory", "broader-trajectory", "Broader regression"))
#let trained = policies.filter(p => p.at(1) in revisions)
#let graded = trained.filter(p => revisions.at(p.at(1)).evaluated)
#assert(graded.len() == policies.len(), message: "This report cites six public evaluations. Refresh the revisions manifest after all six comparisons.")
#let top-score = calc.max(..graded.map(p => comparison(p.at(0)).successes))
#let leaders = graded.filter(p => comparison(p.at(0)).successes == top-score)
#let added-starts = json(evid("broader", "original-public-starts.json")).comparisons.first().runs_in_distribution
#let ridge(run) = json("/outputs/train/" + run + "-trajectory/checkpoints/last/pretrained_model/train_config.json")
#let diagnostic(run, label) = {
  let r = ridge(run)
  ([#label], [#r.fully_visible_opening_frames/#r.episodes], [#calc.round(r.leave_one_episode_out_mean_trajectory_arm_mae_rad, digits: 4)], [#calc.round(r.leave_one_episode_out_arm_mae_rad, digits: 4)])
}
#let transfer-row(p) = {
  let r = transfer.at(p.at(0))
  ([#p.at(2)], [#if r.heldout_dataset.ends-with("broader") [Broader] else [Original]],
   [#calc.round(r.arm_mae_rad, digits: 4)], [#r.gripper_correct/#r.frames])
}
#let public = json("/experiments/public_resources.json")
#let publicrow(label, url, revision) = (
  link(url + "/tree/" + revision, text(fill: rgb("#145856"), underline(label))),
  text(font: "DejaVu Sans Mono", size: 8pt, revision))

#text(size: 10pt, weight: "bold", fill: rgb("#145856"))[Physical AI · Entry Level · Individual project]
#v(3pt)
#text(size: 26pt, weight: "bold")[Learning to stack cups from evaluation feedback]
#v(3pt)
Kan Tippayamontri · Student ID m1461023

= Task Description

A simulated Franka arm must pick up a blue cup and place it on a pink cup in the course kitchen. The public evaluator declares success the first time the centres are within 2 cm along each horizontal axis and the blue centre is 8–10 cm higher. A trial times out after 20 seconds.

The original Action Chunking Transformer (ACT) missed its grasps. A second collection widened the range of starting positions, and a trajectory model used the wrist camera to locate both cups. The trajectory model stacked 5/24 cups when trained on the original collection and 19/24 when trained on the broader one. All four ACT checkpoints scored 0/24.

= Data Collection

The course state machine approaches the blue cup, grasps it, lifts it, moves to the pink cup, releases and retreats. The original reset places blue at (8.95, 6.52) m with ±0.05 m offsets. It places pink at (9.07, 6.43) m with offsets of +0.02 to +0.05 m on both axes. The broader reset samples the full public regions defined in Section 4. Both use the same controller, 11 cm minimum cup separation, lighting, language distribution and cameras.

#table(columns: (1fr, 1fr, 0.7fr, 0.85fr, 0.95fr, 0.95fr),
  table.header([*Collection*], [*Completed attempts*], [*Saved*], [*Frames*], [*Strict ever*], [*Strict final*]),
  ..data-row("baseline", "Original", 48), ..data-row("broader", "Broader", 42))
#cap[*Table 1.* Frames per camera. The last two columns count saved episodes meeting the public geometry at any time and at the last frame. State-machine collection contributed 100%, keyboard teleoperation 0% and self-implemented collection 0%.]

Each 640 × 480 RGB stream has a frame at every 60 Hz control step. The cameras update at 30 Hz. The recorder saved seven arm targets, one gripper command, nine measured joint positions and the object poses. The original run used seed 1701. The broader run completed 33 attempts at seed 1702 and nine at seed 1703. Two three-environment batches were interrupted by GPU firmware timeouts. All 48 initiated broader attempts are accounted for. Only completed successful demonstrations enter training.

#grid(columns: (1fr, 1fr, 1fr), gutter: 4pt,
  image(evid("baseline", "demo-start.png"), width: 100%),
  image(evid("baseline", "demo-lift.png"), width: 100%),
  image(evid("baseline", "demo-end.png"), width: 100%))
#cap[*Figure 1.* Original demonstration 0. From left to right, the front camera at frame 0, wrist camera at frame 297 and front camera at frame 594.]

#pagebreak()
#align(center, image(evid("baseline", "viewer.png"), width: 88%))
#cap[*Figure 2.* The supplied local LeRobot viewer shows both camera streams and per-frame state and action traces from the first original demonstration.]

= Policy Training

*Action Chunking Transformer (ACT).* A shared ImageNet-pretrained ResNet-18 encodes the front and wrist images, resized bilinearly to 120 × 160. A Transformer receives both image embeddings and nine joint positions. It predicts seven absolute arm targets in radians and one gripper command. Object positions are reserved for verification. The policy does not receive them or use the instruction text.

#table(columns: (1fr, 3fr),
  [*Architecture*], [Width 256, four attention heads, feed-forward width 1,024, three encoder layers, one decoder layer and dropout 0.1.],
  [*Action sequence*], [One observation predicts 60 actions. The robot executes 24 before checking its cameras again, every 0.4 simulated seconds.],
  [*Objective*], [Masked L1 behavior-cloning loss. The variational encoder is disabled. Images use ImageNet normalization and robot inputs and actions use training-set statistics.],
  [*Optimization*], [AdamW, batch size 12, seed 17, weight decay 0.0001. Learning rates are 0.0001 for the Transformer and 0.00003 for the backbone.])
Both collections use the same 2,000-update ACT recipe. Timeouts on covered starts motivated extending training from saved model and optimizer states. Figure 4 shows completed training budgets.

*Wrist-camera trajectory regression.* Each recording has 595 aligned actions. At the first frame, the model extracts the largest blue and pink regions in the wrist image. Their four centroid coordinates and the measured seventh joint angle predict all 595 eight-value actions. Ridge regression fits these targets with standardized features, an intercept and penalty 0.15. Standardized features are clipped at ±3.5. During rollout, the policy holds the mean starting arm pose for 30 steps, reads the wrist image once and executes the learned sequence. It uses the demonstrated arm range and binary gripper signs. The camera view and fixed timing are assumptions of this model.

#pagebreak()
= Experimental Results

#sub[Which starting positions did the demonstrations cover?]
The Object Poses specification uses a 2 × 2 grid per cup. Blue spans x = 8.80–9.00 m and pink spans x = 9.00–9.20 m. Both share y = 6.38–6.58 m. Each 10 × 10 cm cell needs an initial position from at least two saved episodes. This requires repeated examples per region and is measurable at the available dataset size. The verifier counts the cups separately.

#grid(columns: (1fr, 1fr), gutter: 5pt,
  align(center)[*Original positions*], align(center)[*Broader positions*],
  heatmap("baseline", "blue"), heatmap("broader", "blue"),
  heatmap("baseline", "pink"), heatmap("broader", "pink"))
#cap[*Figure 3.* Course-verifier heatmaps. The original data meet #met("baseline")/8 cell requirements and the broader data meet #met("broader")/8.]
#table(columns: (1fr, 1fr, 1fr),
  table.header([*Counts by cell*], [*Original*], [*Broader*]),
  [Blue cup], [#counts("baseline", "blue_cup")], [#counts("broader", "blue_cup")],
  [Pink cup], [#counts("baseline", "pink_cup")], [#counts("broader", "pink_cup")])
#cap[Each entry lists low then high x in the lower y row, followed by the upper y row.]

The original set has 36/37 blue starts in the upper-right cell. All four pink cells pass even though the starts span just 2.8 cm in x and 3.0 cm in y, across both midlines. A camera-free pilot also indicated missing blue positions, meeting 3/8 original and 7/8 broader cells in 24 attempts per condition. Early original-policy timeouts and these gaps motivated widening both resets.

In the broader recordings, the upper-left blue cell and lower-left pink cell each contain one start. Two blue starts lie about 3 mm outside the verification rectangle after the recorder’s initial skipped steps. Using the same 24 observed public starts, the original dataset covers 4 and the broader dataset covers #added-starts. Broader collection improved coverage of conditions the robot actually faced. Both datasets fall short of the eight-cell target.

#pagebreak()
#sub[Training loss and public policy performance]
#image("/outputs/evidence/training-loss.png", width: 100%)
#cap[*Figure 4.* LeRobot reported the mean masked L1 loss every 25 updates. Points mark completed training checkpoints and the vertical line marks 2,000 updates. Each curve uses its dataset’s action normalization.]

Original ACT loss fell from 0.696 in the first window to 0.086 at 2,000 updates and 0.045 at 10,000. Those budgets correspond to 1.09 and 5.45 passes through the original frames. #if "broader" in losses [Broader ACT loss fell from #losses.broader.first to #losses.broader.at_2k at 2,000 updates, the equivalent of 1.55 passes through its frames. #if losses.broader.updates == 10000 [It reached #losses.broader.last at 10,000 updates.]]

All six models completed 24 trials on the unchanged public task, for 144 trials in total. Each run used seed 42, three parallel environments and the graded 20-second timeout. “Inside” requires both cups’ starting positions to lie in cells passing that model’s training-set threshold. All other trials are “beyond.”

#table(columns: (1.3fr, 1.1fr, 1.05fr, 1.05fr),
  table.header([*Policy*], [*All public trials*], [*Inside coverage*], [*Beyond coverage*]),
  ..graded.map(eval-row).flatten())
#cap[*Table 2.* Success counts and rates from the course comparator. It classifies the starting positions against each model’s own training set.]
All four ACT checkpoints encountered identical cup positions, lighting and instructions on all 24 trials. Widening the collection moved eight starts into verified coverage. Every ACT checkpoint still timed out on all 24 trials. Neither the expanded coverage nor the fivefold training budget yielded a successful ACT rollout.

The broader trajectory model succeeded in 9/10 covered trials and 10/14 beyond coverage. The original trajectory model succeeded in 1/5 and 4/19, respectively. Only the first three starts had identical cup positions, lighting and instructions between the two trajectory runs. An early reset after success changes which conditions the simulator draws later, even with the same seed.

#pagebreak()
#sub[One public start, two different outcomes]
#grid(columns: (1fr, 1fr, 1fr), gutter: 4pt,
  frame("baseline", "trial-000-step-0000-front"), frame("baseline", "trial-000-step-0360-wrist"),
  frame("baseline", "trial-000-last-observed-front"))
#cap[*Figure 5.* Original ACT at 2,000 updates, trial 0. The front view shows the start. At six seconds the wrist view shows the blue cup beside the fingers. The final front observation shows the cups separated before timeout.]

The first three original-policy trials all placed the blue cup in the lower-right cell, which had only one original demonstration. All three timed out. In an opening front demonstration image, resizing for ACT reduced the blue and pink cups to about five and four pixels across. The missed pickups motivated a second collection and a model using full-resolution wrist images.

#grid(columns: (1fr, 1fr, 1fr), gutter: 4pt,
  frame("broader-trajectory", "trial-000-step-0120-wrist"), frame("broader-trajectory", "trial-000-step-0360-front"),
  frame("broader-trajectory", "trial-000-last-observed-wrist"))
#cap[*Figure 6.* Broader trajectory regression, trial 0. The wrist sees two separated cups at two seconds. The front view shows the blue cup lifted at six seconds. In the final wrist observation it overlaps the pink cup. The evaluator recorded a successful stack.]

The blue cup in trial 0 started at (8.923, 6.382) m. Its cell had one original demonstration and eight broader ones. On the three matched opening trials, the same regression architecture trained on the original data timed out three times. Trained on the broader data, it stacked all three cups.

#sub[Where did the trajectory model still fail?]
#grid(columns: (1fr, 1fr, 1fr), gutter: 4pt,
  frame("broader-trajectory", "trial-008-step-0360-front"), frame("broader-trajectory", "trial-008-step-0480-wrist"),
  frame("broader-trajectory", "trial-008-last-observed-wrist"))
#cap[*Figure 7.* Broader trajectory regression, trial 8. The arm lifts the blue cup. From the wrist the cups partly overlap at eight seconds, but the final view shows the blue cup tilted beside the pink one. This trial timed out.]
The pink cup began at (9.018, 6.443) m in a cell with one broader demonstration. Once the trajectory model commits to a path, it cannot use the wrist view to adjust the placement.

#pagebreak()
#sub[Prediction on held-out demonstrations]
#table(columns: (1fr, 1.1fr, 1.25fr, 1.25fr),
  table.header([*Training set*], [*Both cups detected*], [*Mean trajectory MAE (rad)*], [*Regression MAE (rad)*]),
  ..diagnostic("baseline", "Original"), ..diagnostic("broader", "Broader"))
#cap[*Table 3.* For each held-out episode, both predictors fit only the other demonstrations. Error is averaged over seven arm joints and 595 times. The regression model has a closed-form fit.]
Wrist-image coordinates and joint angle reduce held-out action error for both collections. The broader starts produce more varied trajectories. Table 2 measures the consequences when the robot executes the predicted actions.

#sub[Does ACT predict actions on the other collection?]
#table(columns: (1.2fr, 1fr, 1fr, 1.2fr),
  table.header([*Policy*], [*Held-out data*], [*Arm MAE (rad)*], [*Gripper signs correct*]),
  ..trained.filter(p => p.at(0) in transfer).map(transfer-row).flatten())
#cap[*Table 4.* Each checkpoint sees eight frames per episode from the other dataset. The test takes the first action from a fresh chunk at frames 0, 120, 237, 259, 340, 475, 530 and 594. It uses the deployed image resize, checkpoint processors and unnormalized joint targets.]
On the broader holdout, extending original ACT training lowered arm error from 0.0249 to 0.0236 rad, while gripper agreement fell from 207/208 to 205/208. #if "broader-10k" in transfer [
  On the original holdout, extending broader ACT training reduced arm error from 0.0112 to 0.0102 rad. Both checkpoints matched all 296 gripper commands.
] else [Broader ACT at 2,000 updates reproduced all 296 sampled original gripper signs.] These recorded frames follow a demonstration. In live trials the robot’s own actions determine its next observation. The lower held-out errors did not translate into an ACT stacking success.

#sub[How reliable are the demonstrations?]
All 63 saved demonstrations reached the public geometry at least once. One broader demonstration illustrates the difference between reaching and maintaining the stack. Episode 16 first qualified at frame 508 and last qualified at frame 582. At frame 594 the horizontal offsets were +24.0 mm and −24.9 mm, outside the 20 mm tolerance, despite a vertical offset of 90.0 mm. The recorder’s looser horizontal acceptance test retained the episode. The public evaluator would have ended at its first qualifying step.

= Discussion

Widening the reset increased the number of covered public starts from 4 to #added-starts out of 24. The heatmaps also show that a small cluster can pass all four cells simply by crossing both midlines. Reporting within-cell spread and counting combinations of blue and pink positions would make the coverage test more informative.

The broader collection retained 26 of 42 completed attempts (61.9%). The original retained 37 of 48 (77.1%). The sets differ in size, collection seed and which attempts passed the filter. Equal-sized collections across several seeds would isolate the effect of broadening the reset more cleanly.

The trajectory model uses known colours and aligned timings to learn a path from a small dataset. One broader trajectory trial still failed inside coverage. The verifier checks the starting poses, while the tilted placement in Figure 7 shows an error that develops later. A direct follow-up would collect repeated examples in the two underfilled cells and use a second wrist observation to correct the placement before release.

Both collections sampled lamp intensities from 4,500 to 5,500 and colour temperatures from 5,300 to 5,900 K. Public conditions span 2,500–8,000 and 3,000–6,500 K. The 24 public trials per policy quantify this particular evaluation seed. Private-test results remain unknown.

#pagebreak()
= Work Distribution

Kan Tippayamontri (m1461023) is the sole student contributor and holds 100% of the student responsibility for this individual project. The work covers collection, verification, policy training, evaluation, interpretation and reporting. Codex assisted with implementation, running the experiments and preparing the submission materials. Kan will deliver the presentation in English in person.

= Resources

The course stack uses Isaac Sim 5.1.0, Isaac Lab v2.3.2 and LeRobot 0.4.4. All public evaluations ran on the same GeForce RTX 4090 with driver 580.196.07. The original ACT evaluations used the open kernel module. The follow-up evaluations used the proprietary module with GSP firmware disabled after two collection timeouts. Original ACT training used CUDA. Broader ACT training used a Ryzen 7 8700G CPU.

#table(columns: (1.12fr, 2fr),
  table.header([*Public resource*], [*Published commit*]),
  ..publicrow("Experiment source (GitHub)", public.source, revisions.at("experiment-source").revision),
  ..public.artifacts.map(a => publicrow(a.label, a.url, a.revision)).flatten())
#cap[*Table 5.* Each resource name opens its exact published version. The two Hugging Face datasets include both camera streams, joint data and episode metadata. The model repository includes the weights, configuration and processors used for evaluation.]

*Public download check.* A fresh checkout using the installed Isaac Sim runtime loaded the published checkpoint and its processors. It stacked 20/24 (83.3%) on a second run at seed 42. The six-checkpoint comparison in Table 2 uses the original 19/24 run. The two runs had exactly matching recorded starting factors and instructions in 18 trials, with the same outcome on all 18.

#table(columns: (1.12fr, 2fr), inset: (x: 5pt, y: 3pt),
  table.header([*Evaluated checkpoint*], [*Local artifact commit*]),
  ..trained.map(p => (p.at(2), text(font: "DejaVu Sans Mono", size: 8pt, revisions.at(p.at(1)).revision))).flatten())
#cap[*Table 6.* The experiment archived each evaluated checkpoint locally. Table 5 gives the public Hub revision of the winning checkpoint.]

#leaders.map(p => p.at(2)).join(", ") led the six-checkpoint comparison with #top-score/24. The source repository’s #link(public.source + "/blob/" + revisions.at("experiment-source").revision + "/experiments/README.md")[reproduction guide] gives the commands to download the published files and run the checkpoint. The course evaluator has SHA-256
#text(font: "DejaVu Sans Mono", size: 7pt)[5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf].

Course simulator, public evaluator and verifier. #link("https://github.com/HCIS-Lab/physical-ai26-course-project/tree/c167fd01ba2182773e3c1ebc9c0231b60b691536")[HCIS Lab, pinned course framework]. #linebreak()
ACT method. #link("https://arxiv.org/abs/2304.13705")[Zhao et al. (2023), Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware].
