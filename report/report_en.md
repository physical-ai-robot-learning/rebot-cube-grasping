# Sensor-Observable Grasp Readiness in Staged Reinforcement Learning for a reBot Manipulator

Jeong Hwan Lee · 6 December 2026

## Abstract

A geometric proximity measure can overstate progress toward a grasp when the robot must infer readiness from its own sensors. This study evaluates a two-stage search and approach policy for a reBot B601-DM in Isaac Lab. On a 400-position grid, search handed over in 394 episodes and the jaw mouth came within 7 cm of the cube in 292. A trigger using wrist-image centering, apparent cube area and jaw height fired in zero episodes. An additional 86 episodes allowed grasp and lift to proceed after this trigger, but none entered the grasp stage. A separate perception and inverse-kinematics controller produced an operator-observed lift on hardware. The experiments locate the observed failure at the transition into grasping and limit what can be inferred about the subsequent controller.

Robotic grasping · reinforcement learning · observability · sim-to-real evaluation

![Figure 1](figures/observations.jpg)

Figure 1. Selected S4 simulation frames with front and wrist detections. The displayed approach episodes terminate on a simulator distance criterion. A physical grasp is outside the scope of these recordings. [1]

## 1. Introduction

A robot can move its end effector into the vicinity of a target while leaving the jaws unaligned or the cube poorly resolved in the wrist view. The distinction is important when a learned approach is followed by a programmed grasp sequence. If the trigger for that transition never fires, a nominal end-to-end lift score confounds two components: reaching a graspable state and lifting from it.

This study compares two operational definitions of readiness on the same staged controller. The first uses the simulator's true cube position. The second uses measurements available to the physical robot. A third evaluation changes episode termination to determine whether the readiness failure persists when the controller receives additional time. [2, 3, 4]

## 2. Related work

Soft actor-critic learns off-policy continuous control through an entropy-regularized objective. Distributional reinforcement learning models a distribution over returns with categorical support. The approach policy in this case combines a distributional critic with SAC. The experiment concerns how different evaluation criteria characterize the resulting behavior, without proposing a new optimization algorithm. Isaac Lab supplies the simulation framework. [5, 6, 7, 1]

## 3. System and methods

A single 4 cm cube is placed on a table in the S4 simulation. Front and wrist detections provide object center, visible area and visibility. Cube yaw, an aiming signal and proprioception complete the observation. The search policy first brings the cube into a centered wrist view. A separately trained approach policy then predicts Cartesian corrections, converted to joint motion by differential inverse kinematics. The search policy is frozen while training approach. The critic uses 101 categorical atoms. [1]

The privileged termination checks whether the true distance between the cube and the jaw mouth falls below 7 cm for one frame. The deployable trigger requires adequate wrist-image centering, jaw height and projected cube area simultaneously. These definitions differ in sensing and geometry. For example, meeting a distance threshold does not constrain which side of the jaw aperture the cube occupies. [1]

$$
G_{\mathrm{obs}}=\mathbf{1}\{c\land h\land a\}
$$

Here c, h and a denote fulfillment of the centering, height and projected-area conditions. The grasp rule can only execute after this conjunction becomes true. The evaluator therefore records handover, privileged reach, sensor trigger and lift separately. [1]

## 4. Experimental protocol

All three re-evaluations used the same checkpoint pair, deterministic policy actions and simulation seed 0. Protocol A revisits an 86-cell benchmark over 160 episodes. Protocol B covers a 20 by 20 placement grid with one episode per cell. In A and B a privileged reach can terminate the episode. Protocol C enables the grasp/lift rule and removes that distance termination for 86 placements. Privileged reach is unmeasured in C. Published summaries include episode totals and Wilson intervals, and the accompanying CSVs permit an independent recount. [2, 3, 4]

## 5. Results

**Table 1.** Events per episode in the three S4 re-evaluations. A dash denotes an unmeasured quantity. [2, 3, 4]

| Protocol | Search | Reach | Trigger |
| --- | --- | --- | --- |
| A · repeated | 159/160 | 141/160 | 0/160 |
| B · grid | 394/400 | 292/400 | 0/400 |
| C · extended | 84/86 | — | 0/86 |

Search exceeded 98% in A and B. The fraction reaching the privileged criterion fell from 88.1% on the repeated bench to 73.0% on the larger grid. The sensor trigger remained at zero in each protocol. For B, the reported Wilson 95% interval for the trigger frequency is 0–0.9%. The interval describes this benchmark design; repeated cells and a shared deterministic policy limit the interpretation as a sampled deployment population. [2, 3]

![Figure 2](figures/evaluation.png)

**Fig. 2.** Search handover and privileged reach under the two protocols that measured both events. Fractions use all episodes in each protocol. The sensor trigger had zero events in both. [2, 3]

No lift was recorded in C. Because none of its 86 episodes activated the grasp rule, these runs provide no conditional estimate of lift performance after activation. The additional 86 episodes are useful precisely because A and B could stop early on proximity. [4]

## 6. Hardware observations and limitations

A June camera student and a July residual controller failed in separate physical transfer attempts. Operator notes describe camera appearance and start-pose mismatch for the student and upward movement during intended descent for the residual controller. A separate perception, inverse-kinematics and state-machine controller reached, grasped and lifted a cube following calibration corrections. This observation has no counted trial series or accompanying public video. No physical run of the S4 checkpoint pair was identified. [1]

The conjunction failure does not identify which predicate failed most often. A discriminating follow-up would retain continuous centering error, projected area and jaw height, aligned to the minimum-distance frame for every episode. This would distinguish a narrow image threshold from an approach direction that systematically prevents alignment.

## 7. Conclusion

The search and approach policies frequently localized the cube and reduced geometric distance. They did not produce the sensor evidence required to initiate a grasp in any of 646 simulated episodes. Stage-specific measurement localizes the failure and prevents attribution of the zero lifts to a controller that was never invoked.

## Data and code availability

The three evaluation summaries, episode records and simulated rollouts are public. Research access to the implementation can be requested through the repository. [2, 3, 4, 1]

## References

1. [J. H. Lee, “Staged grasping methods and hardware observations,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/EXPERIMENTS.md)

2. [J. H. Lee, “Repeated-cell benchmark with per-episode outcomes,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/bench86/summary.json)

3. [J. H. Lee, “Spatial-grid grasping evaluation,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/grid400/summary.json)

4. [J. H. Lee, “Extended grasp-enabled simulator evaluation,” project record, 2026.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/staged_e2e/summary.json)

5. [T. Haarnoja, A. Zhou, P. Abbeel and S. Levine, “Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,” ICML, 2018.](https://proceedings.mlr.press/v80/haarnoja18b.html)

6. [M. G. Bellemare, W. Dabney and R. Munos, “A Distributional Perspective on Reinforcement Learning,” ICML, 2017.](https://arxiv.org/abs/1707.06887)

7. [Isaac Lab contributors, “Isaac Lab,” robot learning simulation framework.](https://github.com/isaac-sim/IsaacLab)
