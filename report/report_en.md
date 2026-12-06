# Sensor-Observable Grasp Readiness in Staged Reinforcement Learning for a reBot Manipulator

Jeong Hwan Lee · Technical report · 6 December 2026

## Abstract

In a staged grasping system, a robot has to decide when its own sensors provide enough evidence to close the jaws. I trained a search policy and a Cartesian approach policy on a reBot arm model in Isaac Lab, then evaluated the same checkpoint pair under geometric and sensor-based readiness criteria. Across a 400-placement simulation grid, 394 episodes entered approach and 292 came within 7 cm of the cube. None satisfied the observable grasp trigger. To test whether stopping at proximity had hidden a later grasp, I disabled that stop and enabled the grasp rule on 86 cases. Search handed over in 84 and closure still never started. Episode records locate a second deficit in approach near one edge of the grid. Hardware observations of a cube lift belong to a separate calibrated perception–IK controller. The evidence locates the blocked transition and leaves the responsible sensor predicate unresolved.

**Keywords.** Robotic grasping · staged reinforcement learning · sim-to-real transfer · spatial evaluation

## Introduction

A pick can fail because the robot never finds the cube, approaches from an unusable direction, closes too early, or loses the object while lifting. Counting lifts alone treats all of these events as equivalent. A simulator provides access to intermediate quantities that can separate them. It can also introduce a criterion unavailable to the physical robot, such as exact three-dimensional distance from an object to the mouth of the jaws.

![Selected S4 simulation views of learned approach](figures/observations.jpg)

**Figure 1.** Selected S4 simulation views of learned approach. The policy receives detections from front and wrist cameras. The displayed episodes stop at a distance threshold, before the physical decision to close. [1]

The intervention was to change the evaluation while keeping the trained search and approach policies fixed (Fig. 1). I measured whether their approach crossed a distance threshold known to the simulator, then whether the same behavior could activate the wrist- and height-based rule that starts grasp. Finally I allowed an episode to continue with the grasp rule enabled. These controls separate a failed transition from a rule that never received a valid input. My earlier hardware attempts tested different controllers and are examined separately. [2, 3, 4, 5, 1]

## Related work and the progression from pixels to detections

Soft actor-critic learns off-policy continuous actions with an entropy-regularized objective. Distributional reinforcement learning represents the distribution of returns rather than only their expectation. Both ideas appear in the approach trainer, which uses a categorical critic. The empirical question here concerns what the resulting policy learned to satisfy and what the evaluator counted. No new learning algorithm is proposed. [6, 7, 8]

QT-Opt trains a vision-based action-value model on physical grasp attempts and evaluates the resulting grasp outcomes on unseen objects. Its experimental unit includes the act of closing the gripper. Here the critical failure can occur before closure, making distance and trigger agreement separately observable. The distinction explains why the staged benchmark can diagnose a blocked handover while leaving post-closure competence unresolved. [9]

An early simulator used a privileged-state teacher whose 43-dimensional observation included task information available to the environment. DAgger students imitated teacher actions on states visited by the student, using two 128 × 128 RGB images and 21-dimensional proprioception. Limiting joint deltas inside the action implementation, instead of merely penalizing them in the reward, made the execution limits explicit and repeatable in the deployment loop. The original teacher training curves are unavailable. Historical commit descriptions are insufficient to quantify its success. [5]

![Camera-domain comparison from the June diagnosis](figures/domain.jpg)

**Figure 2.** Camera-domain comparison from the June diagnosis. Rows show front and wrist views, and columns distinguish simulation, real frames and policy inputs. The real wrist view and the rendered one expose different parts of the workspace. [5]

The camera student collapsed or saturated during hardware attempts. Aspect-ratio distortion, glare, background and start-pose differences were recorded (Fig. 2). Replacing images with object detections removes some appearance variation from the action policy but leaves detector sensitivity and camera geometry in the system. It also makes a useful diagnostic possible: the same detection features can define a sensor-based readiness condition, against which an omniscient simulator distance can be compared. [5, 1]

## System, training and competing readiness definitions

The main S4 experiment used a reBot model converted from the project URDF, a single 4 cm cube, and a LeIsaac LiftCube scene in Isaac Lab. A vendor model was separately configured for calibration exploration. The logged S4 training and benches used the project's converted model. This distinction matters when interpreting the available renderings because visually similar scenes can have different camera poses and jaw geometry. [10, 8]

A learned search controller brings a visible, centered cube into the wrist view. A second policy generates Cartesian corrections, with differential inverse kinematics converting them to arm motion. The approach learner receives front and wrist detections, area and visibility, cube yaw, an aiming signal and proprioception. The search controller is frozen while the approach policy trains. The distributional critic has 101 atoms. The documented approach run uses 256 parallel environments, batch 512 and discount 0.97. The deployment rule for closing and lifting remains downstream of both learned stages. [1, 11]

**Table I. Stage completion criteria.** Criteria used in the S4 benches. The reach and sensor criteria each require one qualifying frame in the recorded configuration. [11]

| Event | Information required | Operational meaning |
| --- | --- | --- |
| Search | Controller phase | Search hands over to approach |
| Privileged reach | True 3-D cube and jaw-mouth positions | Distance below 0.07 m for one frame |
| Sensor trigger | Wrist centering, projected cube area and jaw height | Center threshold 0.15, area fraction 0.23, height limit 0.07 m, held one frame |
| Lift | Grasp-rule execution and outcome | Only interpretable when the rule can start |

Let c, a and h denote the logged configuration’s centering, apparent-area and height predicates at a candidate frame (Table I). The deployable decision requires their intersection. A simulator distance check uses a different information set.

$$
\begin{aligned}G_{\rm sensor}(t)&=\mathbf{1}\{c(t)\land a(t)\land h(t)\},\\G_{\rm geom}(t)&=\mathbf{1}\{d_{\rm jaw,cube}(t)<0.07\,\mathrm{m}\}.\end{aligned}
$$

A centering predicate can fail with correct depth if the cube lies to the side. The area predicate can fail despite a small Euclidean distance when the wrist camera looks away. These are geometric examples of how the gates can disagree, not observed explanations for individual episodes. The archived binary fields record the conjunction but do not identify which of its components blocked a given attempt. [11]

### Interpreting the historical learning curves

I trained the approach controller with detection and robot-state features and evaluated it on a fixed set of placements throughout development. Fixed-set benches and curriculum sweeps were logged separately. The fixed-set series repeatedly put high search and privileged-reach scores alongside a zero deployable trigger. The curriculum curve could also rise while the downstream trigger stayed silent, because different entry points used a privileged distance criterion whose threshold was not stored with each sweep. The original curves preserve this distinction in their panel labels (Fig. 3). [11, 1]

![Historical training diagnostics from the project](figures/bench_history.png)

**Figure 3.** Historical training diagnostics from the project. The left panel shows the sequence of fixed-set benches for the search, privileged approach and observable criteria. The right panel shows a curriculum sweep series under its own success definition. Rates are interpreted within each panel. [11, 1]

A training curve alone cannot show whether more time in approach would lead to closure. The separate A, B and C protocols address this limitation by holding the trained checkpoint pair fixed and varying the placements or termination rules. A and B measure how far the same behavior progressed under two sampling schemes. C specifically gives the grasp rule an opportunity to run. The historical curves explain why that last intervention was necessary; the per-episode records make its result inspectable. [2, 3, 4]

## Evaluation design and population weighting

Historical fixed-set benches evaluated successive approach checkpoints using deterministic actions, 32 simulator environments and no domain randomization. Across 120 benches, search ranged from 92.1% to 99.4%, privileged reach from 84.0% to 95.2%, and the observable trigger remained at zero. Training curriculum sweeps also logged a value called RSR, but their success configurations could use privileged distance thresholds ranging from 7 to 14 cm. The per-sweep thresholds were not attached to individual log records. Those sweep percentages are therefore unsuitable as exact replications of the later 7 cm evaluation. [11, 1]

**Table II. Three protocols for the same checkpoint pair.** Three seeded re-evaluations of the same checkpoint pair. A and B can terminate on proximity. C leaves the grasp rule enabled and continues beyond a geometric approach. [2, 3, 4]

| Protocol | Cases / episodes | Sampling | Reach interpretation |
| --- | --- | --- | --- |
| A · repeated benchmark | 86 / 160 | Unequal revisits to nominal cells | Measured in each episode |
| B · spatial grid | 400 / 400 | One placement per 20 × 20 cell | Measured in each episode |
| C · extended sequence | 86 / 86 | One episode per nominal case | Distance termination disabled |

A gives greater weight to cases that recur (Table II). In the CSV, 16 cases appear once, 66 twice, and four three times. These counts sum to 160 episodes across 86 cases. Two estimands are therefore legitimate: the episode-weighted rate and the mean of the 86 within-case rates. They answer different questions about the same data. Protocol B avoids that distinction by visiting each cell once, but a uniform grid need not reproduce an actual distribution of physical cube placements. [12, 13]

Formally, let nᵢ count visits to placement i, yᵢ count its positive reaches, and C be the number of visited placements. The episode estimate weights a location in proportion to its visits. The case estimate gives its within-location success fraction the same influence as every other location.

$$
\widehat p_{\rm episode}=\frac{\sum_i y_i}{\sum_i n_i},\qquad \widehat p_{\rm case}=\frac{1}{C}\sum_{i=1}^{C}\frac{y_i}{n_i}.
$$

All three protocols used seed zero. Wilson intervals summarize the recorded binomial counts under their working sampling model. They do not cover uncertainty from unseen scene families, detector calibration or retraining. The report gives counts before percentages so the reader can reconstruct each estimand. [2, 3, 4]

## Stagewise reanalysis of search, reach and grasp readiness

**Table III. Stage counts across protocols.** Recount from the episode files. “Search only” denotes handover without measured privileged reach. In C, geometry was unmeasured, so this column has no defined value. [12, 13, 4]

| Protocol | No handover | Search only | Search and reach | Observable trigger |
| --- | --- | --- | --- | --- |
| A | 1 | 18 | 141 | 0 / 160 |
| B | 6 | 102 | 292 | 0 / 400 |
| C | 2 | — | — | 0 / 86 |

Among the 159 A episodes that entered approach, 141 met the distance condition (88.7%) (Table III). Among the 394 B handovers, 292 did so (74.1%). No episode met the proximity condition without a recorded handover in either CSV. These conditional rates locate the performance difference after search more precisely than the unconditional totals of 88.1% and 73.0% (Fig. 4). They do not turn geometric reach into sensor-observable readiness. [12, 13]

![Unconditional frequencies for search and privileged reach in A and B](figures/evaluation.png)

**Figure 4.** Unconditional frequencies for search and privileged reach in A and B. Each bar uses all episodes in that protocol. The sensor trigger was never active. [2, 3]

In A, equal weighting of the 86 within-case proportions gives 81.4% privileged reach, compared with 88.1% when each episode receives equal weight. Four revisited cases have mixed reach outcomes. Thus “performance on 86 cells” cannot be reconstructed by simply attaching the episode fraction to the cell count. In C, 84 of 86 episodes handed over and none activated the grasp. Its zero observed lifts follow mechanically from that missing prerequisite. The conditional probability of lifting once the rule has started is unidentified by C because its denominator is zero. [12, 4]

### Why the weighting difference has a direction

The repeated benchmark allows the 6.7 percentage-point gap between episode and placement weights to be reconstructed directly. Among the sixteen placements visited exactly once, only three reached the distance threshold (Table IV). The sixty-six placements visited twice contributed 126 reaches in 132 episodes. The four placements visited three times reached in all twelve episodes. Thus the archived episode distribution gives its largest multiplicities to placements with strong observed reach. The sampling record does not identify why particular placements were revisited. [12]

**Table IV. Reach by placement multiplicity.** Privileged reach stratified by observed visit count in protocol A. Each row is a disjoint set of placements. A mixed placement reached in at least one, but not all, recorded visits. [12]

| Visits per placement | Placements | Episodes | Reaches | Mixed placements |
| --- | --- | --- | --- | --- |
| One | 16 | 16 | 3 | 0 |
| Two | 66 | 132 | 126 | 4 |
| Three | 4 | 12 | 12 | 0 |

Equal weighting places each of the sixteen single-visit locations on the same footing as a location visited three times. Episode weighting instead answers what happened across the actual set of starts. A single placement with a mixed record also shows why converting each location to “ever reached” would give a third and less conservative measure. An invariant result emerges across all of these choices: the sensor trigger remained zero, irrespective of which visited placement received greater weight. [12]

## Spatial heterogeneity on the 400-position grid

To locate the unconditional deficit in protocol B, the 20 distinct logged y coordinates were sorted and partitioned into four contiguous bands of five levels each (Fig. 5). Each band contains all 20 x levels and therefore exactly 100 placements. This is a descriptive, post hoc grouping of existing data. The axes are the simulator coordinates stored in the CSV, avoiding an interpretation of “near” and “far” that depends on an undocumented physical viewpoint. [13]

![Cellwise reanalysis of the 400 episodes](figures/grid.png)

**Figure 5.** Cellwise reanalysis of the 400 episodes. Each marker identifies a cube placement and its furthest measured stage. A search-only cell handed over to approach but did not cross the privileged 7 cm distance threshold. No cell triggered a grasp. [13]

**Table V. Stage completion by coordinate band.** Search remained frequent across y bands while geometric reach varied sharply. [13]

| Logged y band (m) | Search / 100 | Reach / 100 | Trigger / 100 |
| --- | --- | --- | --- |
| −1.035 to −0.915 | 100 | 98 | 0 |
| −0.885 to −0.765 | 97 | 97 | 0 |
| −0.735 to −0.615 | 98 | 87 | 0 |
| −0.585 to −0.465 | 99 | 10 | 0 |

The highest-coordinate band supplied 90 of the 108 episodes that missed privileged reach, even though 99 of its 100 episodes entered approach (Table V). The same aggregation across four x bands gave 70, 75, 81 and 66 reach events. These results motivate investigating commanded approach trajectories in the affected region. They do not identify whether the cause was arm reachability, view orientation, detection geometry or another correlated property of the placements. [13]

The outer y bands differ even when compared at each logged x coordinate. I compared the five lowest and five highest y positions at each of the twenty x values, with five distinct placements per band. At all twenty x values the lower-y band had more geometric reaches, with two to five additional reaches per five placements. This matched-coordinate recount rules out unequal sampling of x as the explanation for the band difference. Cube yaw and wrist initialization can still vary across rows, and each cell has only one observation. [13, 14]

### Testing the early-termination explanation

The standard benchmark could end while the cube was still visible in the wrist camera. Reaching one frame within 7 cm was sufficient for its geometric endpoint. An approach could plausibly continue to center the cube and increase apparent area after this instant. If so, terminating at the distance event would create an artificial deficit in sensor readiness. I tested that explanation by running the same pair of policies on 86 nominal placements with geometric termination disabled and the grasp rule allowed to execute. [11, 4]

The resulting 84 handovers and zero activations rule out early distance termination as a sufficient explanation on those runs. A narrower uncertainty remains. The recorded binary fields do not distinguish a jaw that is too high at peak image area from a cube that stays off-center throughout approach. Those possibilities require joint measurements in the same frame. Comparing a minimum height reached at one time with a maximum apparent area reached at another can imply a feasible grasp pose that never existed. [4, 11]

A useful hardware comparison already exists at an earlier stage of development. The June student had to process two real camera images. The front and wrist images went through different viewpoints and the 16:9 input was compressed to a square, altering the apparent shape and scale of the cube. In July, a separate residual policy accumulated joint corrections and rose during a commanded descent. These observations motivated treating image geometry and executed motion as separate failure modes in the later evaluation. They cannot substitute for an S4 run on hardware. [5, 1]

## Hardware transfer and interpretation of the zero trigger count

The two physical learned-controller attempts preceded the S4 checkpoint pair (Table VI). The June student operated on real images after training on simulation. The July residual SAC controller added corrections to a programmed reach. During the recorded failure the arm rose when it should have descended and residual commands accumulated toward joint limits. These are distinct policies, with distinct observed problems. Neither attempt constitutes a hardware test of the staged pair used in A, B and C. [5, 1]

**Table VI. Evidence by controller generation.** Attribution of evidence across controller generations. [5, 10, 1]

| Controller | Deployment evidence | Supported interpretation |
| --- | --- | --- |
| June image student | Physical attempt and input diagnosis | Camera and state mismatch accompanied failed execution |
| July residual policy | Operator notes from physical arm | Commanded motion failed during intended descent |
| S4 search + approach | Seeded simulation CSVs and videos | Frequent proximity, no sensor trigger |
| Perception–IK state machine | Physical operator notes | Cube lifted in observed executions without a counted series |

A separate perception pipeline estimated the cube pose, solved the arm geometry and sequenced reach, grasp and lift. Notes describe a full pick, a recheck of a forward-kinematics height correction, and a later calibration-file loading correction. The earlier residual-control codebase included contributions by a colleague. The repository attributes those files separately from the hardware observations I report here. [15] Those observations establish that this arm and apparatus could lift a cube under that controller. The absent trial count and video prevent measurement of repeatability or comparison with S4. [1]

The S4 condition failed on every recorded episode, including C after removing proximity termination. A targeted instrumentation change would retain wrist-centering residual, area fraction and jaw height at each candidate grasp, together with the minimum-distance frame. It would distinguish a systematically misaligned trajectory from an otherwise suitable pose rejected by one threshold. Logging the entire sequence also avoids mistaking a one-frame contact with a boundary for a stable grasp configuration. This is an untested follow-up design. [11, 4]

## Discussion

Three choices materially change the interpretation of this benchmark: which event counts as success, which unit gets equal weight, and whether termination permits the downstream controller to run. Replacing the sensor trigger with privileged distance produces many positive observations but represents a different decision. Replacing episode weights with case weights changes the repeated-bench reach estimate by about 6.7 percentage points. Finally, an early termination cannot answer whether additional approach time would have activated grasp. Protocol C addresses that concern but still yields no observed trigger. [12, 13, 4]

The spatial result suggests a productive decomposition of the next experiment. Within each y band, hold cube yaw and wrist start fixed where possible, record approach distance and the three sensor residuals over time, and measure the frequency of reaching each prerequisite. A matched counterfactual evaluation could apply alternate thresholds offline to recorded trajectories before changing training. That would distinguish a threshold-definition effect from the need to learn a different approach. Physical validation would additionally require a calibrated detector and an outcome recorded after closure. None of these proposed comparisons was run here.

### Limits of the analysis

Each grid placement was observed once with a fixed seed. Bands are descriptive summaries of this grid, not independently replicated treatments. Spatial association cannot assign causation to an individual coordinate. The archived records support a recount of events but not re-scoring of invisible per-frame predicates or a success rate for an uninvoked rule. Historical training summaries mix different thresholds and grids. Their main value is documenting persistence of the sensor failure during development. [11, 13]

## Conclusion

The learned controller often found and approached a cube. Its deployed observation rule never received the conjunction required to begin a grasp in the 646 recorded simulation episodes. The spatial and conditional analyses locate the deficit more precisely than a pooled lift rate, while preserving the distinction between a simulated approach and a physically observed pick.

## Data and code availability

The article's conditional rates, case weighting and coordinate bands can be recomputed from the public episode files. The project includes videos, protocol definitions and training-bench records. Research access to implementation may be requested through the repository. [12, 13, 4, 11] The accompanying script reproduces the quantitative comparisons from those files. [14]

## References

1. [J. H. Lee, “Staged grasping methods and hardware observations,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/EXPERIMENTS.md)

2. [J. H. Lee, “Repeated-cell benchmark with per-episode outcomes,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/bench86/summary.json)

3. [J. H. Lee, “Spatial-grid grasping evaluation,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/grid400/summary.json)

4. [J. H. Lee, “Extended grasp-enabled simulator evaluation,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/staged_e2e/summary.json)

5. [J. H. Lee, “The June teacher–student transfer experiment,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/docs/stage_2026-06_teacher_student.md)

6. [T. Haarnoja, A. Zhou, P. Abbeel and S. Levine, “Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,” ICML, 2018.](https://proceedings.mlr.press/v80/haarnoja18b.html)

7. [M. G. Bellemare, W. Dabney and R. Munos, “A Distributional Perspective on Reinforcement Learning,” ICML, 2017.](https://arxiv.org/abs/1707.06887)

8. [Isaac Lab contributors, “Isaac Lab,” robot learning simulation framework.](https://github.com/isaac-sim/IsaacLab)

9. [D. Kalashnikov et al., “Scalable Deep Reinforcement Learning for Vision-Based Robotic Manipulation,” CoRL, PMLR 87, 2018.](https://proceedings.mlr.press/v87/kalashnikov18a.html)

10. [J. H. Lee, “Simulation versions and hardware validation record,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/docs/simulation_versions.md)

11. [J. H. Lee, “S4 training and evaluation protocols,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/README.md)

12. [J. H. Lee, “Per-episode records for the repeated 86-placement benchmark,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/bench86/episodes.csv)

13. [J. H. Lee, “Per-episode records for all four hundred grid placements,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/grid400/episodes.csv)

14. [J. H. Lee, “Python script reproducing numerical comparisons from the public records,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/report/reproduce_tables.py)

15. [J. H. Lee, “Authorship and provenance of the reBot code and hardware experiments,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/docs/provenance.md)
