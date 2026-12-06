# Sensor-Observable Grasp Readiness in Staged Reinforcement Learning for a reBot Manipulator

Jeong Hwan Lee · Technical report · 6 December 2026

## Abstract

A learned arm may approach a cube closely without producing sufficient sensor evidence to close its jaws. This study evaluates that distinction in a staged reBot controller using logged training benches and three seeded simulator protocols. On a 400-position grid, search handed over in 394 episodes and privileged proximity occurred in 292, while the deployable grasp trigger remained inactive. A reanalysis of the episode records reveals that placement matters: four equally sized bands of the logged y coordinate yielded 98, 97, 87 and 10 proximity events despite 97–100 search handovers per band. A separate run permitting grasp and lift still never triggered the grasp. Hardware observations from earlier policies and a calibrated perception–IK controller establish the scope of physical evidence. The data identify the failing transition but do not identify which trigger component caused it.

**Keywords.** Robotic grasping · staged reinforcement learning · sim-to-real transfer · spatial evaluation

## Introduction

A pick can fail because the robot never finds the cube, approaches from an unusable direction, closes too early, or loses the object while lifting. Counting lifts alone treats all of these events as equivalent. A simulator provides access to intermediate quantities that can separate them. It can also introduce a criterion unavailable to the physical robot, such as exact three-dimensional distance from an object to the mouth of the jaws.

![Selected S4 simulation views of learned approach](figures/observations.jpg)

**Figure 1.** Selected S4 simulation views of learned approach. The policy receives detections from front and wrist cameras. The displayed episodes stop at a distance threshold, before the physical decision to close. [1]

This report asks whether proximity predicts readiness under the robot's own sensing rule. It follows the policy from a teacher/student prototype to a staged detector-based controller, reconstructs the per-episode funnels, and examines how placement and repeated sampling alter the measured result. The hardware controller that achieved a lift is described separately because it uses a different mechanism. [2, 3, 4, 5, 1]

## Related work and the progression from pixels to detections

Soft actor-critic learns off-policy continuous actions with an entropy-regularized objective. Distributional reinforcement learning represents the distribution of returns rather than only their expectation. Both ideas appear in the approach trainer, which uses a categorical critic. The empirical question here concerns what the resulting policy learned to satisfy and what the evaluator counted. No new learning algorithm is proposed. [6, 7, 8]

QT-Opt trains a vision-based action-value model on physical grasp attempts and evaluates the resulting grasp outcomes on unseen objects. Its experimental unit includes the act of closing the gripper. Here the critical failure can occur before closure, making distance and trigger agreement separately observable. The distinction explains why the staged benchmark can diagnose a blocked handover while leaving post-closure competence unresolved. [9]

An early simulator used a privileged-state teacher whose 43-dimensional observation included task information available to the environment. DAgger students imitated teacher actions on states visited by the student, using two 128 × 128 RGB images and 21-dimensional proprioception. Limiting joint deltas inside the action implementation, instead of merely penalizing them in the reward, made the execution limits explicit and repeatable in the deployment loop. The original teacher training curves are unavailable. Historical commit descriptions are insufficient to quantify its success. [2]

![Camera-domain comparison from the June diagnosis](figures/domain.jpg)

**Figure 2.** Camera-domain comparison from the June diagnosis. Rows show front and wrist views, and columns distinguish simulation, real frames and policy inputs. The real wrist view and the rendered one expose different parts of the workspace. [2]

The camera student collapsed or saturated during hardware attempts. Aspect-ratio distortion, glare, background and start-pose differences were recorded. Replacing images with object detections removes some appearance variation from the action policy but leaves detector sensitivity and camera geometry in the system. It also makes a useful diagnostic possible: the same detection features can define a sensor-based readiness condition, against which an omniscient simulator distance can be compared. [2, 1]

## System, training and competing readiness definitions

The main S4 experiment used a reBot model converted from the project URDF, a single 4 cm cube, and a LeIsaac LiftCube scene in Isaac Lab. A vendor model was separately configured for calibration exploration. The logged S4 training and benches used the project's converted model. This distinction matters when interpreting the available renderings because visually similar scenes can have different camera poses and jaw geometry. [10, 8]

A learned search controller brings a visible, centered cube into the wrist view. A second policy generates Cartesian corrections, with differential inverse kinematics converting them to arm motion. The approach learner receives front and wrist detections, area and visibility, cube yaw, an aiming signal and proprioception. The search controller is frozen while the approach policy trains. The distributional critic has 101 atoms. The documented approach run uses 256 parallel environments, batch 512 and discount 0.97. The deployment rule for closing and lifting remains downstream of both learned stages. [1, 11]

**Table 1.** Criteria used in the S4 benches. “Held” denotes the number of frames the criterion must persist in the recorded configuration. [11]

| Event | Information required | Operational meaning |
| --- | --- | --- |
| Search | Controller phase | Search hands over to approach |
| Privileged reach | True 3-D cube and jaw-mouth positions | Distance below 0.07 m for one frame |
| Sensor trigger | Wrist centering, projected cube area and jaw height | Center threshold 0.15, area fraction 0.23, height limit 0.07 m, held one frame |
| Lift | Grasp-rule execution and outcome | Only interpretable when the rule can start |

Let c, a and h denote the logged configuration’s centering, apparent-area and height predicates at a candidate frame. The deployable decision requires their intersection. A simulator distance check uses a different information set.

$$
G_{\rm sensor}(t)=\mathbf{1}\{c(t)\land a(t)\land h(t)\},\qquad G_{\rm geom}(t)=\mathbf{1}\{d_{\rm jaw,cube}(t)<0.07\,\mathrm{m}\}.
$$

A centering predicate can fail with correct depth if the cube lies to the side. The area predicate can fail despite a small Euclidean distance when the wrist camera looks away. These are geometric examples of how the gates can disagree, not observed explanations for individual episodes. The archived binary fields record the conjunction but do not identify which of its components blocked a given attempt. [11]

## Evaluation design and population weighting

Historical fixed-set benches evaluated successive approach checkpoints using deterministic actions, 32 simulator environments and no domain randomization. Across 120 benches, search ranged from 92.1% to 99.4%, privileged reach from 84.0% to 95.2%, and the observable trigger remained at zero. Training curriculum sweeps also logged a value called RSR, but their success configurations could use privileged distance thresholds ranging from 7 to 14 cm. The per-sweep thresholds were not attached to individual log records. Those sweep percentages are therefore unsuitable as exact replications of the later 7 cm evaluation. [11, 1]

**Table 2.** Three seeded re-evaluations of the same checkpoint pair. A and B can terminate on proximity. C leaves the grasp rule enabled and continues beyond a geometric approach. [3, 4, 5]

| Protocol | Cases / episodes | Sampling | Reach interpretation |
| --- | --- | --- | --- |
| A · repeated benchmark | 86 / 160 | Unequal revisits to nominal cells | Measured in each episode |
| B · spatial grid | 400 / 400 | One placement per 20 × 20 cell | Measured in each episode |
| C · extended sequence | 86 / 86 | One episode per nominal case | Distance termination disabled |

A gives greater weight to cases that recur. In the CSV, 16 cases appear once, 66 twice, and four three times. These counts sum to 160 episodes across 86 cases. Two estimands are therefore legitimate: the episode-weighted rate and the mean of the 86 within-case rates. They answer different questions about the same data. Protocol B avoids that distinction by visiting each cell once, but a uniform grid need not reproduce an actual distribution of physical cube placements. [12, 13]

Formally, let nᵢ count visits to placement i, yᵢ count its positive reaches, and C be the number of visited placements. The episode estimate weights a location in proportion to its visits. The case estimate gives its within-location success fraction the same influence as every other location.

$$
\widehat p_{\rm episode}=\frac{\sum_i y_i}{\sum_i n_i},\qquad \widehat p_{\rm case}=\frac{1}{C}\sum_{i=1}^{C}\frac{y_i}{n_i}.
$$

All three protocols used seed zero. Wilson intervals summarize the recorded binomial counts under their working sampling model. They do not cover uncertainty from unseen scene families, detector calibration or retraining. The report gives counts before percentages so the reader can reconstruct each estimand. [3, 4, 5]

## Stagewise reanalysis of search, reach and grasp readiness

**Table 3.** Recount from the episode files. “Search only” denotes handover without measured privileged reach. In C, geometry was unmeasured, so this column has no defined value. [12, 13, 5]

| Protocol | No handover | Search only | Search and reach | Observable trigger |
| --- | --- | --- | --- | --- |
| A | 1 | 18 | 141 | 0 / 160 |
| B | 6 | 102 | 292 | 0 / 400 |
| C | 2 | — | — | 0 / 86 |

Among the 159 A episodes that entered approach, 141 met the distance condition (88.7%). Among the 394 B handovers, 292 did so (74.1%). No episode met the proximity condition without a recorded handover in either CSV. These conditional rates locate the performance difference after search more precisely than the unconditional totals of 88.1% and 73.0%. They do not turn geometric reach into sensor-observable readiness. [12, 13]

![Unconditional frequencies for search and privileged reach in A and B](figures/evaluation.png)

**Figure 3.** Unconditional frequencies for search and privileged reach in A and B. Each bar uses all episodes in that protocol. The sensor trigger was never active. [3, 4]

In A, equal weighting of the 86 within-case proportions gives 81.4% privileged reach, compared with 88.1% when each episode receives equal weight. Four revisited cases have mixed reach outcomes. Thus “performance on 86 cells” cannot be reconstructed by simply attaching the episode fraction to the cell count. In C, 84 of 86 episodes handed over and none activated the grasp. Its zero observed lifts follow mechanically from that missing prerequisite. The conditional probability of lifting once the rule has started is unidentified by C because its denominator is zero. [12, 5]

## Spatial heterogeneity on the 400-position grid

To locate the unconditional deficit in protocol B, the 20 distinct logged y coordinates were sorted and partitioned into four contiguous bands of five levels each. Each band contains all 20 x levels and therefore exactly 100 placements. This is a descriptive, post hoc grouping of existing data. The axes are the simulator coordinates stored in the CSV, avoiding an interpretation of “near” and “far” that depends on an undocumented physical viewpoint. [13]

![Cellwise reanalysis of the 400 episodes](figures/grid.png)

**Figure 4.** Cellwise reanalysis of the 400 episodes. Each marker identifies a cube placement and its furthest measured stage. A search-only cell handed over to approach but did not cross the privileged 7 cm distance threshold. No cell triggered a grasp. [13]

**Table 4.** Search remained frequent across y bands while geometric reach varied sharply. [13]

| Logged y band (m) | Search / 100 | Reach / 100 | Trigger / 100 |
| --- | --- | --- | --- |
| −1.035 to −0.915 | 100 | 98 | 0 |
| −0.885 to −0.765 | 97 | 97 | 0 |
| −0.735 to −0.615 | 98 | 87 | 0 |
| −0.585 to −0.465 | 99 | 10 | 0 |

The highest-coordinate band supplied 90 of the 108 episodes that missed privileged reach, even though 99 of its 100 episodes entered approach. The same aggregation across four x bands gave 70, 75, 81 and 66 reach events. These results motivate investigating commanded approach trajectories in the affected region. They do not identify whether the cause was arm reachability, view orientation, detection geometry or another correlated property of the placements. [13]

## Hardware transfer and interpretation of the zero trigger count

The two physical learned-controller attempts preceded the S4 checkpoint pair. The June student operated on real images after training on simulation. The July residual SAC controller added corrections to a programmed reach. During the recorded failure the arm rose when it should have descended and residual commands accumulated toward joint limits. These are distinct policies, with distinct observed problems. Neither attempt constitutes a hardware test of the staged pair used in A, B and C. [2, 1]

**Table 5.** Attribution of evidence across controller generations. [2, 10, 1]

| Controller | Deployment evidence | Supported interpretation |
| --- | --- | --- |
| June image student | Physical attempt and input diagnosis | Camera and state mismatch accompanied failed execution |
| July residual policy | Operator notes from physical arm | Commanded motion failed during intended descent |
| S4 search + approach | Seeded simulation CSVs and videos | Frequent proximity, no sensor trigger |
| Perception–IK state machine | Physical operator notes | Cube lifted in observed executions without a counted series |

A separate perception pipeline estimated the cube pose, solved the arm geometry and sequenced reach, grasp and lift. Notes describe a full pick, a recheck of a forward-kinematics height correction, and a later calibration-file loading correction. Those observations establish that this arm and apparatus could lift a cube under that controller. The absent trial count and video prevent measurement of repeatability or comparison with S4. [1]

The S4 condition failed on every recorded episode, including C after removing proximity termination. A targeted instrumentation change would retain wrist-centering residual, area fraction and jaw height at each candidate grasp, together with the minimum-distance frame. It would distinguish a systematically misaligned trajectory from an otherwise suitable pose rejected by one threshold. Logging the entire sequence also avoids mistaking a one-frame contact with a boundary for a stable grasp configuration. This is an untested follow-up design. [11, 5]

## Discussion

Three choices materially change the interpretation of this benchmark: which event counts as success, which unit gets equal weight, and whether termination permits the downstream controller to run. Replacing the sensor trigger with privileged distance produces many positive observations but represents a different decision. Replacing episode weights with case weights changes the repeated-bench reach estimate by about 6.7 percentage points. Finally, an early termination cannot answer whether additional approach time would have activated grasp. Protocol C addresses that concern but still yields no observed trigger. [12, 13, 5]

The spatial result suggests a productive decomposition of the next experiment. Within each y band, hold cube yaw and wrist start fixed where possible, record approach distance and the three sensor residuals over time, and measure the frequency of reaching each prerequisite. A matched counterfactual evaluation could apply alternate thresholds offline to recorded trajectories before changing training. That would distinguish a threshold-definition effect from the need to learn a different approach. Physical validation would additionally require a calibrated detector and an outcome recorded after closure. None of these proposed comparisons was run here.

### Limits of the analysis

Each grid placement was observed once with a fixed seed. Bands are descriptive summaries of this grid, not independently replicated treatments. Spatial association cannot assign causation to an individual coordinate. The archived records support a recount of events but not re-scoring of invisible per-frame predicates or a success rate for an uninvoked rule. Historical training summaries mix different thresholds and grids. Their main value is documenting persistence of the sensor failure during development. [11, 13]

## Conclusion

The learned controller often found and approached a cube. Its deployed observation rule never received the conjunction required to begin a grasp in the 646 recorded simulation episodes. The spatial and conditional analyses locate the deficit more precisely than a pooled lift rate, while preserving the distinction between a simulated approach and a physically observed pick.

### Data and code availability

The article's conditional rates, case weighting and coordinate bands can be recomputed from the public episode files. The project includes videos, protocol definitions and training-bench records. Research access to implementation may be requested through the repository. [12, 13, 5, 11]

## References

1. [J. H. Lee, “Staged grasping methods and hardware observations,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/EXPERIMENTS.md)

2. [J. H. Lee, “The June teacher–student transfer experiment,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/docs/stage_2026-06_teacher_student.md)

3. [J. H. Lee, “Repeated-cell benchmark with per-episode outcomes,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/bench86/summary.json)

4. [J. H. Lee, “Spatial-grid grasping evaluation,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/grid400/summary.json)

5. [J. H. Lee, “Extended grasp-enabled simulator evaluation,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/staged_e2e/summary.json)

6. [T. Haarnoja, A. Zhou, P. Abbeel and S. Levine, “Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,” ICML, 2018.](https://proceedings.mlr.press/v80/haarnoja18b.html)

7. [M. G. Bellemare, W. Dabney and R. Munos, “A Distributional Perspective on Reinforcement Learning,” ICML, 2017.](https://arxiv.org/abs/1707.06887)

8. [Isaac Lab contributors, “Isaac Lab,” robot learning simulation framework.](https://github.com/isaac-sim/IsaacLab)

9. [D. Kalashnikov et al., “Scalable Deep Reinforcement Learning for Vision-Based Robotic Manipulation,” CoRL, PMLR 87, 2018.](https://proceedings.mlr.press/v87/kalashnikov18a.html)

10. [J. H. Lee, “Simulation versions and hardware validation record,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/docs/simulation_versions.md)

11. [J. H. Lee, “S4 training and evaluation protocols,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/README.md)

12. [J. H. Lee, “Per-episode records for the repeated 86-placement benchmark,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/bench86/episodes.csv)

13. [J. H. Lee, “Per-episode records for all four hundred grid placements,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/grid400/episodes.csv)
