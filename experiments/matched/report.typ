#set document(title: "Which demonstrations improve cup stacking?", author: "Kan Tippayamontri")
#let ink = rgb("#192e38")
#let teal = rgb("#145856")
#let quiet = rgb("#415d68")
#set page(paper: "a4", margin: (left: 19mm, right: 19mm, top: 18mm, bottom: 19mm),
  footer: context [
    #set text(size: 8.5pt, fill: quiet)
    Kan Tippayamontri · m1461023 #h(1fr) Robot Learning from Evaluation Feedback  /  #counter(page).display()
  ])
#set text(font: "Liberation Sans", size: 11.4pt, fill: ink, lang: "en")
#set par(leading: .57em, spacing: .81em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => block(above: 12pt, below: 6pt)[
  #text(size: 17pt, weight: "bold", fill: teal)[#counter(heading).display() #it.body]
]
#show link: set text(fill: teal)
#let sub(body) = block(above: 13pt, below: 7pt, text(size: 12.7pt, weight: "bold", body))
#let tag(body) = block(above: 0pt, below: 8pt, text(size: 9pt, weight: "bold", fill: teal, tracking: .075em, upper(body)))
#let cap(body) = block(above: 4pt, below: 9pt, text(size: 9.3pt, fill: quiet, body))
#let top(body) = block(below: 7pt, text(size: 16.5pt, weight: "bold", fill: teal, body))
#let panel(body) = block(width: 100%, inset: 9pt, fill: rgb("#eaf4f2"), stroke: (left: 2pt + teal), above: 9pt, below: 9pt, body)
#let here = "/outputs/matched-v1/"
#let fig(k, w: 100%, ext: "svg") = align(center, image(here + "figures/" + k + "." + ext, width: w))
#let rows(k) = csv(here + "tables/" + k + ".csv", row-type: dictionary)
#let tbl(n, ..cells) = block(width: 100%, above: 6pt, below: 5pt)[
  #set text(size: 9.8pt)
  #table(columns: (1fr,) + (auto,) * (n - 1), stroke: (x: none, y: .45pt + rgb("#cbdada")),
    fill: (_, y) => if y == 0 { rgb("#e2efee") }, inset: (x: 5pt, y: 5pt),
    align: (x,y) => if x == 0 {left} else {right}, ..cells)
]
#let public = json("/experiments/matched/resources.json")
#let demo(k) = image("/outputs/evidence/baseline/demo-" + k + ".png", width: 100%)
#tag[Physical AI  /  Entry level  /  December 2026]
#text(size: 24pt, weight: "bold")[Which demonstrations improve \ cup stacking?]
#v(3pt)
#text(size: 11pt, fill: quiet)[Kan Tippayamontri · m1461023   /   Robot Learning from Evaluation Feedback]
#v(6pt)
= Task Description
A Franka Panda must grasp a blue cup, carry it to a pink cup and place it on top in HCIS-CupStacking-SingleArm-v0. Both starting positions and the lighting vary. The robot receives two RGB views and nine measured joint positions. Each control step sets seven absolute arm angles and a gripper command. A trial lasts up to 20 seconds for scoring. The generalization axis is Object Poses.
#sub[What should the next 24 demonstrations cover?]
The original study used evaluation feedback to collect demonstrations from sparse spatial regions. Success rose from 19/24 to 24/24 on the broader collection. The rollouts did not share all starting conditions, and the collection procedure also changed. To isolate the sampling choice, I compared two ways to extend the same 26 demonstrations under an equal accepted-data budget.
#fig("pipeline")
#cap[*Figure 1.* Both arms use the same controller, acceptance rules and regression procedure. A separate sample of 100 scenarios was locked before new models were evaluated.]
#sub[What counts as a successful stack?]
The supplied evaluator credits the first step when the horizontal coordinate errors are each at most 2 cm and the blue origin is 8–10 cm above the pink origin. It can award a hit before release. A supplementary measure asks whether the geometry holds with the gripper open throughout the last second of an extended 20-second trace.
#panel[*Main finding.* In the primary comparison, random additions led to 96/100 first hits and coverage-guided additions to 94/100. Three scenarios improved and five regressed. Across three collection seeds, the averages were 96.0 and 95.7 hits. The study did not establish a benefit from targeting.]
#panel[*A second question concerns coverage.* Both historical 50-episode datasets passed all eight spatial checks. On the same 100 starts, one policy reached the geometric criterion 25 times and the other 96. The checks omit density and joint support.]
#pagebreak()

= Data Collection
#sub[Historical demonstration sets]
The supplied state machine uses simulator poses to plan the grasp, transport and release. Seed 1701 yielded 37 accepted episodes in 48 attempts. The broader pose settings yielded 21/33 at seed 1702 and 5/9 at 1703. Both broader jobs ended early. The 26 accepted episodes are retained in every broader extension. All 63 scripted demonstrations reached the public criterion, although Broader episode 16 lost the stack before the last frame.
#tbl(5, [Training set], [Episodes], [State machine], [Manual keyboard], [Custom assisted],
  [Baseline-37], [37], [37 (100%)], [0], [0],
  [Baseline-50], [50], [37 (74%)], [0], [13 (26%)],
  [Broader-26], [26], [26 (100%)], [0], [0],
  [Broader-50], [50], [26 (52%)], [0], [24 (48%)],
  [Each new control], [50], [50 (100%)], [0], [0])
#cap[*Table 1.* Counts are nested. The two historical final sets contain 100 distinct demonstrations. New controls share the 26 originals. Percentages classify the controller used for motion.]
#sub[Who operated the keyboard?]
The historical additions used a terminal interface with inverse kinematics, neutral holds, waypoint assistance and corrections. An AI assistant issued commands and inspected feedback. I count this as a self-implemented keyboard-assisted method because the brief describes manual teleoperation by a human. The interface used keyboard controls. A record of 41 attempts includes 13/15 accepted for Baseline and 23/26 for Broader. An earlier pilot supplies the last Broader addition. Practice outside the log has no reliable denominator.
#align(center, image("/outputs/evidence/baseline/viewer.png", width: 83%))
#cap[*Figure 2.* An original demonstration in the supplied LeRobot viewer. The recorder stores front and wrist RGB at 640 × 480, joint state and commands. Control and logging run at 60 Hz, cameras at 30 Hz.]
#pagebreak()

#tag[Data collection  /  Experimental design]
#top[Collecting the controls]
The first verification found sparse blue and pink cells in Broader-26. In archived trial 8 the robot reached the vicinity of the lower-left pink target but lost the stack. That pink cell had only one training example. This observation motivated collecting in underrepresented cells. It cannot tell us how the same budget would perform under random collection.
#grid(columns: (1fr, 1fr, 1fr), gutter: 4pt, demo("start"), demo("lift"), demo("end"))
#cap[*Figure 3.* Recorded frames during approach, lift and placement. Privileged cup coordinates were available to the demonstration controller and the verifier. The learned policies never receive them.]
#sub[One intervention, with equal accepted counts]
The historical addition combined an earlier pilot, varying corrections and manually directed recovery. Those choices cannot be replayed as a fixed sampling rule. I kept historical Broader-50 as a separate reference and built fresh random and targeted extensions of Broader-26. Both use the supplied state machine with the same camera settings, light and yaw distributions, recorder and filters. Actual lighting and yaw draws vary with the collection seed.

*Random.* Draw the blue position uniformly in the 20 cm square centred on (8.90, 6.48) m and the pink position in the square centred on (9.10, 6.48) m. Resample both when their centres are closer than 11 cm.

*Targeted.* Choose a least-populated cell for each cup, break ties by seeded draw and sample uniformly within that cell pair subject to the same separation. Count pending assignments within each batch of eight. Refresh the counts from accepted observations between batches. Only training records influence these choices.
#sub[Deciding which demonstrations to keep]
Both arms require the scripted check, public geometry throughout the last 12 frames, an open command with each finger at least 35 mm from zero, hand height more than 12 cm above blue, and final blue speed below 2 cm/s. Keep the first 24 qualifying episodes in attempt order. Log surplus successes and all rejections. This conditions both samples on controller success and can change the accepted spatial distribution.

The recorder omits the first five actions. Each new episode contributes 595 frames. Every prospective set contains 29,750 frames. The historical Baseline-50 and Broader-50 had 34,933 and 42,822 frames. Equal episode counts did not equalize training exposure there.
#panel[*Collection cost.* Across three seeds per strategy, 77/144 random and 74/216 targeted attempts qualified, including surplus. Targeting repeatedly revisited the sparse upper-left blue cell. Only 23 of 131 such attempts qualified, close to the random arm’s 6/33 in that cell. These descriptive fractions include adaptive sampling.]
#pagebreak()

= Policy Training
#sub[Action Chunking with Transformers (ACT)]
ACT uses ImageNet-initialized ResNet-18 visual features from the front and wrist RGB views and the nine measured joints. Each image is resized to 120 × 160 and standardized by channel. State and action use dataset-specific means and standard deviations. The Transformer uses width 256, four attention heads, a 1,024-unit feedforward block, three encoder layers, one decoder layer, dropout 0.1 and no variational encoder. A 60-step prediction supplies 24 actions before a new query. The queue resets between trials.

Training used seed 17, batches of 12, six workers, masked L1 loss and AdamW with weight decay 0.0001. The learning rates were 0.0001 for the policy and 0.00003 for the backbone. Each run resumed from 2,000 to 10,000 updates with full precision. The original Broader run used CPU. The original Baseline and both expanded runs used GPU.
#sub[Camera-conditioned trajectory regression]
The training vector contains the blue and pink wrist-image centroids in pixels and measured joint 7 in radians. Joint 7 tracks wrist rotation, a possible source of image-coordinate variation because the demonstrator perturbs yaw by up to 0.15 rad. Only rows 0–374 of the native image are used to exclude the fingers. With RGB in $[0,1]$, blue requires $B-R > 0.08$ and $B-G > 0.055$. Pink requires $R-G > 0.16$ and $B-G > 0.12$. Use the largest connected component with at least 20 pixels per mask.

Standardize each feature by its training mean and population standard deviation, floored at $10^(-5)$. Replace missing standardized values with zero and clip at ±3.5. All training openings had two detections. Append a constant as the first column of $X$. With each aligned trajectory flattened into one row of $Y$ (595 × 8 outputs), the fitted weights are
$ W = (X^top X + 0.15 D)^(-1) X^top Y, quad D = "diag"(0,1,1,1,1,1). $
The intercept is unpenalized. For mixed lengths, piecewise linear interpolation maps the first action, final grasp, final release and last action to indices 0, 235, 515 and 594. Arm angles interpolate linearly. The gripper takes the preceding sample. Scripted sets already have equal length.

At rollout, command the mean starting arm configuration with the majority initial grip sign for 30 steps, then observe once. Bound each arm command by its training range, close for negative gripper predictions and open otherwise. Execute the cached plan and hold its last command. The 0.5 s settling period allows the wrist view to stabilize. The penalty and timing came from the archived configuration. No saved sweep establishes their optimality.
#panel[*Information boundary.* Collection and post-hoc analysis use simulator positions. The fitted policy receives a camera image and one measured joint. A separate test removes each feature group while keeping the recorded motions, opening view and timing fixed.]
#pagebreak()

= Experimental Results
#sub[Object Poses verification and the original rollouts]
The verifier splits each public 20 × 20 cm square into four 10 × 10 cm cells. The x bounds are 8.80–9.00 m for blue and 9.00–9.20 m for pink. Both y ranges are 6.38–6.58 m. This grid covers the evaluation domain while allowing repeat examples at a small budget. A cell passes with at least two recorded starts. A trial is inside when both cups lie in passing cells.
#fig("marginal", w: 89%)
#cap[*Figure 4.* Counts at the first recorded step. Axes increase rightward and upward. Orange marks a failed check. The four historical sets pass 5, 8, 6 and 8 of 8 respectively. Two blue starts outside the grid remain in each broader set.]
#tbl(5, [Archived ridge checkpoint], [Seed], [Inside], [Outside], [Overall],
  [Baseline-37], [42], [1/5], [4/19], [5/24],
  [Baseline-50], [42], [6/24], [—], [6/24],
  [Broader-26], [42], [9/10], [10/14], [19/24],
  [Broader-26 repeat], [42], [11/12], [9/12], [20/24],
  [Broader-50], [42], [24/24], [—], [24/24],
  [Broader-50], [43], [24/24], [—], [24/24],
  [Broader-50 fresh checkout], [42], [22/24], [—], [22/24])
#cap[*Table 2.* Supplied public evaluator, three parallel slots and 24 trials per row. A dash indicates zero trials. All four original ACT evaluations scored 0/24. No private evaluation was available.]
Slots automatically reset when a policy finishes, even while others continue. With seed 42, only 15 starting configurations matched across Baseline runs and six across Broader runs. Both broader policies succeeded on all six shared starts. The unpaired gain of five cannot be attributed to targeting.

An additional archived left-edge stress test gave Broader-50 13/24 outside blue coverage at seed 44. It used a different sampler. There were no such outside trials in the public Broader-50 runs.
#pagebreak()

#tag[Experimental results  /  Matched rollouts]
#top[The same 100 starts for every policy]
The fixed sample P000–P099 uses seed 618203, independent streams for lighting and wording, the public position bounds and separation rule, identity cup orientations and the prescribed robot reset. Light intensity spans 2,500–8,000 and colour temperature 3,000–6,500 K. Collection intensity spanned 4,500–5,500. The scenario file and grader hashes were locked before scoring. No new demonstrations or model settings were selected from these 100 starts.

Five fixed batches of 20 retain identical slot assignments. Disable automatic resets, call the unmodified geometric test after every step and continue for 1,200 steps. Reset positions, rotations, joint states, velocities, light attributes and prompts matched across policies. Independent renders varied. For the six historical ridge and ablation rerenders, mean absolute RGB differences from the reference were about 3.3 wrist and 4.3 front on a 0–255 scale. ACT received the cached first images. Ridge observes after its own settling commands. Ablations share the Broader-50 opening image. The renderer logged occasional discarded frames during collection and one ablation. All accepted recordings decoded to the expected lengths. Repeated intermediate images remain possible.
#fig("matched", w: 94%)
#cap[*Figure 5.* First-hit rates with 95% Wilson intervals. These are supplementary outcomes on public-distribution draws. They do not replace official rollout logs.]
#tbl(6, [Policy], [Inside], [Outside], [Misses], [Median hit], [Sustained],
  [Baseline-37], [16/32], [15/68], [69], [8.95 s], [12/100],
  [Baseline-50], [25/100], [—], [75], [8.97 s], [10/100],
  [Broader-26], [62/65], [32/35], [6], [8.95 s], [57/100],
  [Broader-50], [96/100], [—], [4], [8.92 s], [65/100])
#cap[*Table 3.* Completion times condition on a hit. Sustained requires geometry, an open command and at least 70 mm measured finger separation throughout the final second.]
#tbl(7, [Before → after], [Both], [Gain], [Loss], [Neither], [Δ pp], [Exact p],
  [Baseline 37 → 50], [20], [5], [11], [64], [−6], [.210],
  [Broader 26 → 50], [92], [4], [2], [2], [+2], [.688],
  [Baseline → Broader, 50], [24], [72], [1], [3], [+71], [< .001])
#cap[*Table 4.* Exact two-sided McNemar tests condition on discordant trials. The first two changes are compatible with sampling variation. The last comparison also changes the training distribution and collection mix.]
#pagebreak()

#tag[Experimental results  /  Collection strategy]
#top[Random versus coverage-guided additions]
#let arms = rows("collection")
#let summary = rows("summary")
#let pairs = rows("pairs")
#let spatial = rows("spatial")
#let nick(id) = if id.starts-with("random") {"Random " + id.last()} else {"Targeted " + id.last()}
#let armdata = arms.map(a => {
  let n = a.dataset
  let s = summary.find(row => row.model == n)
  let d = spatial.find(row => row.dataset == n)
  (nick(n), a.seed, a.attempts_to_quota, a.attempted, a.rejected, a.surplus,
    d.passed + "/8", s.success, s.stable)
}).flatten()
Every row appends the first 24 accepted records to exactly the same 26 originals. Each fit uses the same regression, camera processing, alignment and 100 test scenes. The primary contrast is Targeted 1 minus Random 1. Further seeds assess sensitivity to collection randomness.
#fig("control", w: 83%)
#cap[*Figure 6.* Success counts with Wilson 95% intervals. The shared starting policy is Broader-26. The historical mixed-method Broader-50 is excluded from this intervention.]
#tbl(9, [Arm], [Seed], [At 24], [Tried], [Reject], [Extra], [Pass], [Hit], [Sustain], ..armdata)
#cap[*Table 5.* “At 24” is the number of attempts to the 24th acceptance. “Tried” includes the remainder of that eight-slot batch. Rejects fail at least one quality test. Extra qualifying episodes are unused. Both endpoints are counts out of 100.]
#let comparisons = pairs.filter(p => p.original.starts-with("random") and p.outcome == "success")
#tbl(7, [Random → targeted], [Both], [Gain], [Loss], [Neither], [Δ pp], [p],
  ..comparisons.map(p => (p.original.last() + " → " + p.comparison.last(),p.both,p.gained,p.lost,p.neither,str(int(float(p.difference_pp))),if p.exact_p == "" {"—"} else {str(calc.round(float(p.exact_p),digits: 3))})).flatten())
#cap[*Table 6.* Paired first hits. P-values refer to the two fitted policies in each row. Reusing the same scenarios across collection seeds precludes interpreting the rows as independent sets of test trials.]
#panel[*The primary comparison gave no evidence of an advantage.* Targeting gained three first hits and lost five (−2 points). Sustained outcomes moved in the other direction, with 39 shared successes, 22 gains, 19 losses and 20 shared misses (+3 points, p = .755). Across seeds, first-hit differences were −2, +2 and −1 percentage points. Three pairs are insufficient to establish equivalence.]
#pagebreak()

#tag[Experimental results  /  Coverage]
#top[How much of the joint distribution is represented?]
Let $p_i$ be the fraction of in-grid records in cell $i$. The normalized Shannon entropy is $H = frac(-sum_(i:p_i > 0) p_i ln(p_i), ln(K))$ with $K=4$ for one cup and $K=16$ for the joint configuration. A paired count excludes a record if either cup is outside its grid. Entropy measures spread beyond the two-example threshold.
#fig("joint", w: 100%)
#cap[*Figure 7.* Joint counts by lower-left, lower-right, upper-left and upper-right cells. Zeros and singletons flag sparse combinations. Counts above twice the uniform expectation flag concentration. All 16 pairs can meet the 11 cm separation rule, although the feasible area varies.]
#fig("entropy", w: 81%)
#cap[*Figure 8.* Normalization uses all cells. Two inherited blue outliers remain in each broader extension. Random 1 and 3 each have one further out-of-grid start after settling.]
Baseline-50 occupies 12/16 pairs. One holds 22 examples. Broader-50 occupies 14/16, with at most seven per pair. Its two missing combinations both have pink in the lower-left and blue in a right-hand cell. Joint entropy is .685 versus .897. Targeting raised joint entropy in each prospective pair (.840 → .927, .873 → .896 and .899 → .903). Random 2 had just one upper-left blue start and was retained without supplementation.
#pagebreak()

#tag[Experimental results  /  Geometry]
#top[Relative motion and distance to training]
For each demonstration, subtract the blue xy position from the pink xy position. The vector length and angle from positive x summarize the requested transport. A negative angle points toward decreasing y. Both out-of-grid starts and in-grid starts contribute to this analysis.
#fig("relative", w: 95%)
#cap[*Figure 9.* Median, quartiles, 1.5 interquartile-range whiskers and outliers. These are initial displacements, independent of the path executed by the arm.]
Mean (Δx, Δy) in centimetres changed from (16.3, −5.0) to (17.8, −3.8) for Baseline and from (20.1, 1.4) to (21.0, 0.5) for Broader. At 50 examples, mean transport distance was 18.7 versus 22.6 cm. Direction had a standard deviation of 13.8° versus 23.7°. The broader set includes a wider range of carries.
#sub[Where do the failures occur?]
For each test start, compute the nearest Euclidean distance to any training record in the four-dimensional vector (blue x, blue y, pink x, pink y). The evaluation coordinates are the specified reset positions. Training positions are measured at the first recorded step. A short settling displacement therefore enters the distance estimate.
#fig("proximity", w: 94%)
#cap[*Figure 10.* Quartiles are computed independently for each dataset, with 25 scenarios each. They order proximity within a dataset. They do not impose identical absolute cutoffs across datasets.]
Baseline-50 hit on 15, 10, 0 and 0 trials across increasing distance quartiles. Its successful starts averaged 3.4 cm from training and failures 7.9 cm. Broader-50 had 25, 24, 23 and 24 hits and corresponding means of 4.9 and 5.5 cm. Four misses provide little evidence for a trend. Distance can also track workspace difficulty and collection bias.
#pagebreak()

#tag[Experimental results  /  Visual conditioning]
#top[Do the image features affect execution?]
Leave one episode out, recompute the training mean, scale, missing-value replacement and joint bounds in that fold, and predict the omitted trajectory. Score the seven raw arm targets in radians and the binary gripper sign separately. Each rollout then uses a fit to all 50 historical Broader demonstrations. Only the feature columns change.
#fig("ablation", w: 97%)
#cap[*Figure 11.* Leave-one-out arm error and 100 paired rollouts per model. Error bars show Wilson 95% intervals. The mean model has only an intercept.]
#tbl(6, [Broader-50 inputs], [MAE (rad)], [Grip], [Hits], [95% CI], [Sustained],
  [None], [.10105], [99.80%], [0], [0–3.7%], [0],
  [Joint 7], [.10096], [99.80%], [0], [0–3.7%], [0],
  [Centroids], [.06241], [99.80%], [96], [90.2–98.4%], [64],
  [Centroids and joint 7], [.05853], [99.80%], [96], [90.2–98.4%], [65])
#cap[*Table 7.* The aligned gripper schedule makes the sign metric nearly trivial. The mean trajectory and the joint-only fit missed the grasp on 92 and 91 trials, respectively.]
#sub[Interpretation of the ablation]
The centroids recover 96 hits over the mean with no losses. The full and centroid-only models hit exactly the same 96 scenarios. Their sustained outcomes diverged on 13 trials, with seven gains and six losses for the full model (exact p = 1). Joint 7 improved offline fit, while its value after the common home command was approximately 0.789 rad on every test start. It could adjust the regression intercept here but conveyed no trial-specific pose information.
#sub[Which region changed?]
#tbl(5, [Blue starting region], [LL], [LR], [UL], [UR],
  [Baseline-37], [2/23], [7/24], [6/21], [16/32],
  [Baseline-50], [4/23], [5/24], [6/21], [10/32],
  [Broader-26], [21/23], [24/24], [19/21], [30/32],
  [Broader-50], [23/23], [24/24], [19/21], [30/32])
#cap[*Table 8.* Matched first hits. In the pink lower-left cell that motivated expansion, Broader changed from 18/20 to 19/20. Random 2 scored 76/79 inside and 20/21 outside its verified cells, all outside starts having blue in the upper-left. See regions.csv for every model.]
#pagebreak()

#tag[Experimental results  /  Manipulation stages]
#top[Grasp, lift, transport and release]
The public score is unchanged. For diagnosis, a grasp proxy requires six consecutive steps of commanded closure, 25–70 mm finger separation, a hand within 35 mm horizontally and 4–14 cm above the cup. Lift requires at least 6 cm elevation while held for three steps relative to median height at steps 30–59. Transport requires the held, raised cup within 5 cm of pink. Placement requires a transport followed by an opening and a hit at or after opening.
#fig("failures", w: 93%)
#cap[*Figure 12.* Exclusive trajectory categories, each row totaling 100. “Lost after first hit” includes geometry reached during grasp and absent after release. A geometric hit remains a public success. Other includes no closure and ambiguous traces.]
#tbl(6, [Historical policy], [Grasp], [Lift], [Transport], [Placement], [Hit],
  [Baseline-37], [77], [71], [60], [27], [31],
  [Baseline-50], [88], [59], [43], [22], [25],
  [Broader-26], [100], [100], [100], [90], [94],
  [Broader-50], [100], [97], [97], [92], [96])
#cap[*Table 9.* Counts out of 100. The first four columns require successive landmarks. Hit is evaluated independently. These kinematic proxies cannot prove contact.]
Among never-hit trials, a failed grasp proxy after a closing command precedes failed lift in the classification. A drop requires losing elevation below 4 cm before release without reaching transport. Other released misses count as incorrect placement. Ambiguous cases stay unclassified by mechanism. The historical Broader extension reduced placement misses from six to one, but three new lift failures appeared. In the first prospective pair, targeting removed one lift failure but increased placement misses from three to six.
#pagebreak()

#tag[Experimental results  /  Action Chunking with Transformers]
#top[Training loss and closed-loop success]
#fig("loss", w: 96%)
#cap[*Figure 13.* Logged masked L1 loss every 25 updates, with eight-report rolling means overlaid. Each run continued from the 2k checkpoint. Loss is in normalized action units.]
#tbl(6, [Data], [Step 25], [2k], [10k], [Hits at 2k], [Hits at 10k],
  [Baseline-37], [.696], [.086], [.045], [0/24], [0/24],
  [Broader-26], [.716], [.089], [.049], [0/24], [0/24],
  [Baseline-50], [.699], [.116], [.065], [5/100], [7/100],
  [Broader-50], [.727], [.127], [.075], [0/100], [8/100])
#cap[*Table 10.* The first two rows use the archived official protocol and the last two use the frozen supplement. The change between rows combines protocol and training data.]
On Broader-50 at 2k, ACT never commanded closure. At 10k it closed in 81 trials, met the grasp proxy in 46 and lifted in 17. Eight trials gained a hit and none lost one (exploratory exact p = .0078). Only two met the sustained criterion. Baseline-50 gained five and lost three hits (p = .727). Larger budgets helped some checkpoints, but the residual failures begin early.
#sub[An actual reset-image problem]
#fig("reset", w: 97%, ext: "png")
#cap[*Figure 14.* Archived wrist images at reset and a fresh view of trial 3 (zero-based). The first archived view misses the table. Subsequent resets often retained the preceding scene.]
The shared launcher now renders four times before consuming the reset observation. On the 24 archived starts, replacing only the first RGB pair changed Broader-26 at 10k from 1 to 2 hits (one gain, zero losses, exact p = 1). The other three checkpoints stayed at zero. Even replay with the archived first image differed from the official zero under the supplementary rendering schedule. A separate corrected Broader-26 10k launcher run scored 3/24 at seed 42. Only nine starts matched the archive after early finishes. Stale images alone are insufficient to explain the failures.
#pagebreak()

#tag[Experimental results  /  Action diagnostics]
#top[When does the policy depart from the demonstration?]
I reconstructed three training starts from the first scripted batches, including the randomized wrist yaw and five unrecorded actions. Replaying 595 commands under collection dynamics reproduced the saved joint and cup trajectories exactly at recorded precision. All three replays reached the geometric criterion under both collection and default damping.

Teacher forcing supplies the recorded image pair and joints every 24 steps. Closed-loop ACT receives its own observations on the same starts. The measured errors compare the first 595 commands at corresponding time indices. They include both tracking errors and changes in timing.
#fig("act-trace", w: 98%)
#cap[*Figure 15.* Broader-26 episode 0. Vertical guides mark reference closing and opening at indices 235 and 515. Each prediction executes 24 actions per query. The supplement plots all seven joints and the gripper.]
#tbl(5, [Checkpoint], [Teacher MAE], [Closed MAE], [Close], [Open],
  [Broader-26, 2k], [.02070 rad], [.11140 rad], [275], [Never],
  [Broader-26, 10k], [.00864 rad], [.07434 rad], [249], [597])
#cap[*Table 11.* Closed-loop command transitions on the illustrated start. The autonomous trial continues beyond the 595 recorded commands.]
All three prefixed 2k training-start attempts missed grasp. At 10k, two hit under collection damping and three under default damping. The demonstrator changes arm damping from 4 to 10 and finger damping from 100 to 10. This shift affects timing. A three-case diagnostic cannot estimate population performance. Normalization, joint ordering, absolute targets, camera order, queue resets and checkpoint checks found no further interface mismatch.

In a separate transfer check, Broader-26 at 10k reached .01020 rad arm MAE and 296/296 correct gripper signs on eight sampled frames per Baseline-37 episode. Those frames share only 37 trajectories. The network can predict individual commands even when successive autonomous actions lead it away from the recorded states.
#pagebreak()

#tag[Experimental results  /  Observed outcomes]
#top[Reaching the target and keeping the stack]
#fig("outcomes", w: 92%, ext: "png")
#cap[*Figure 16.* Cropped front, wrist and cropped front views at 6.0, 8.8 and 10.4 seconds. Top, Baseline-37 on P000 missed the grasp. Middle, Broader-50 on P000 hit but later lost the stack. Bottom, Broader-50 on P001 sustained the stack. Categories use the entire trace, including the final second.]
= Discussion
The first-hit rule can conceal a release problem. On 95 of Broader-50’s 96 hits the first qualifying step still had a close command. Of the 96 hits, 65 persisted with an open gripper throughout the final second. Relative to Broader-26, 19 starts gained persistence and 11 lost it (46 shared, 24 neither, p = .200). The difference between endpoints is large even where the historical comparison is inconclusive.

This scene has a repeatable sequence of movements, fixed camera geometry and distinctive cup colours. Both centroids were detected in all 700 separately rendered opening frames of the historical and ablation cohorts. Within each model the absolute correlations between the corresponding pixel and world coordinates exceeded .999. These positions were used only for this diagnostic. Alignment lets the regression adapt their positions while preserving common timing. The resulting open-loop policy has no way to correct a slip. Performance under camera displacement, unseen lighting, other cup shapes or a physical robot remains unknown.

All six prospective models missed placement on P007. Each had six to eight examples in that blue upper-right and pink lower-right cell pair. Pink lay just 2.3 mm from its right boundary. Several examples in a large cell can leave a particular edge poorly supported.
#pagebreak()

#tag[Discussion  /  Implications]
#top[What the evidence supports]
Targeted 1 raised joint entropy from Random 1’s .840 to .927. Yet mean nearest distance was 5.07 versus 5.03 cm. Random 1 succeeded on all 13 test starts in unobserved cell pairs. Interpolation and a 94/100 starting score leave little room for a first-hit gain. Over three seeds, first-hit counts averaged 96.0 (sample SD 0.0) for random and 95.7 (SD 2.1) for targeted. Equal totals concealed different misses. Reaching quota took 44.7 versus 71.0 attempts on average. The experiment measured one coverage rule under a shared scripted controller. It cannot establish how a different targeting rule or a human operator would perform.

Binary verification is useful for finding holes in the collection. It discards density beyond two examples, joint structure, relative transport direction and execution quality. These quantities also change together in the historical sets. A strong association with success does not identify which property mattered most.

Offline imitation and closed-loop reliability measure different things. The Broader-26 ridge error was .01091 rad, lower than .05853 for Broader-50 despite slightly fewer hits. Variable demonstrations make prediction harder. For ACT, small early deviations change later observations and closing time. Additional training and fresh resets only partly recovered performance. A follow-up should evaluate recovery demonstrations and contact-based release feedback on a development set, then freeze a new test sample.

= Work Distribution
*Kan Tippayamontri (m1461023), 100% of student responsibility.* The sole student is responsible for the task, study design, data, implementation, evaluation, interpretation and submission. AI assistance included the historical keyboard operation and coding. OpenAI Codex performed the supplementary audit, scripted the new experiments, ran simulations and training, analyzed results, and drafted the revised report and figures. These percentages allocate responsibility among students.
= Resources
#let rev = sys.inputs.at("source-revision", default: "main")
#let a = public.artifacts
#let article(n) = {
  let r = a.at(n)
  link(r.url + "/tree/" + r.revision)[#r.label]
}
#block(inset: 8pt, fill: rgb("#edf4f3"), width: 100%)[
  #set text(size: 11pt)
  #set par(leading: .64em)
  #show link: it => text(fill: teal, underline(it))
  *Code and evidence* \
  #link(public.source + "/tree/" + rev + "/experiments/matched")[Reproduction guide and code] · #link(public.source + "/tree/" + public.source_revision)[Original code] \
  #article(12) · #article(13)
  #v(.14em)
  *Six controlled datasets* \
  #article(6) · #article(8) · #article(10) #h(1em) #article(7) · #article(9) · #article(11)
  #v(.14em)
  *Historical datasets and policies* \
  #article(0) · #article(1) · #article(2) \
  #article(3) · #article(4) · #article(5)
]
*Reproduction.* Follow the linked guide from a clean checkout. The manifest pins each public dataset, checkpoint and evidence archive and records SHA-256 checksums. The CPU workflow rebuilds results from logged states and actions. Fresh simulations used Isaac Sim 5.1.0, Isaac Lab 2.3.2, LeRobot 0.4.4 and an RTX 4090. Rendering can vary even when reset states match.
#v(.25em)
#cap[*Method sources.* Physical AI, Robot Learning from Evaluation Feedback, course brief §§5–7. Zhao et al., Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware, RSS 2023, ACT. Implementation details follow the supplied simulator and LeRobot policy code.]
