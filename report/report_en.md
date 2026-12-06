# When is a cube within grasp?
Jeong Hwan Lee · Technical report · 6 December 2026

## Abstract
A robot can approach a cube closely while its cameras still provide insufficient evidence to close the jaws. I tested that distinction on a simulated reBot B601-DM with separately trained search and approach policies. On a 400-position grid, search handed over in 394 episodes and the jaws came within 7 cm of the true cube position in 292. The sensor-based trigger fired in zero. A further 86 episodes allowed the grasp sequence to continue, but none entered it. On physical hardware, an independent perception-and-kinematics controller produced an operator-observed lift. These experiments expose different failure points in a pick. [1–4]

![Staged approach in Isaac Lab](../media/project2/hero_s4_rollouts_e3712k_2026-11-02.gif)
Figure 1. Selected simulation views from the four-position demonstration. Front and wrist detections drive the policy. The rendered episodes stop when the simulator records a close approach.

## What reaches the controller
In the S4 Isaac Lab environment, a single 4 cm cube sits on the table. The policy receives front and wrist detections, their visibility and area, cube yaw, an aiming signal and proprioception. A search controller moves until the wrist view contains a centered cube. A second controller predicts Cartesian corrections, which differential inverse kinematics converts to arm motion. The policy sees detection features rather than full images. Ground-truth cube position is available to the evaluator. [4, 5]

I trained the search policy first, froze it and trained the approach policy with a distributional SAC critic. To trigger the grasp sequence on a physical robot, the controller must observe sufficient wrist-image centering, projected cube area and the correct jaw height together. A second evaluation criterion asks only whether the true distance from the jaw mouth to the cube dips below 7 cm for a frame. This distinction lets the experiment locate the stage at which a pick stalls. [4]

<!-- page -->

## What the three seeded evaluations measure
All runs used the same checkpoint pair and seed. Bench A revisits 86 nominal cells over 160 episodes. Grid B places the cube once in each of 400 cells. Both can terminate on privileged reach. In protocol C the distance termination is disabled and the grasp rule is enabled, allowing the controller to continue after approach. C does not measure privileged reach. [1–3]

| Protocol | Search handover | Within 7 cm | Sensor trigger |
|---|---|---|---|
| A · repeated bench | 159 / 160 | 141 / 160 | 0 / 160 |
| B · spatial grid | 394 / 400 | 292 / 400 | 0 / 400 |
| C · grasp enabled | 84 / 86 | Unmeasured | 0 / 86 |

Moving from the repeated bench to the larger grid reduced the fraction reaching the distance threshold from 88.1% to 73.0%. Search exceeded 98% in both. The sensor trigger remained at zero across all 646 episodes, including the extended episodes in C. The grid's reported Wilson 95% interval for the trigger rate is 0–0.9%. These placements and repeated cells come from distinct protocols. Pooling them as independent samples of real-world picks would give a misleading uncertainty estimate. [1–3]

## Failure interpretation and hardware
The rule for closing the jaws was never exercised in C. Consequently the zero observed lifts do not identify a defect in the closing rule itself. The clearest next diagnostic would record the three trigger predicates separately against jaw pose. It would distinguish a controller that approaches from the wrong angle from an image criterion that is too restrictive. This is a proposed follow-up.

Earlier physical deployments of a camera student and a residual controller failed. Operator notes describe visual differences from simulation and, on the residual path, a command that raised the arm during descent. A separate perception, inverse-kinematics and state-machine path achieved reach, grasp and lift after calibration corrections. There is no counted hardware series or corresponding public lift video. The S4 checkpoint pair evaluated above has no identified physical run. [4]

The linked per-episode files support an independent recount of handovers, trigger events and terminations. The four rendered examples illustrate the approach geometry. They were selected for visualization and cannot estimate performance. [1–4]

<!-- page -->

## References and experimental records

1. [Lee, J. H. Repeated-cell benchmark. Seeded simulator evaluation summary.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/bench86/summary.json)

2. [Lee, J. H. Spatial grid. Seeded simulator evaluation summary.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/grid400/summary.json)

3. [Lee, J. H. Staged end-to-end evaluation with the grasp rule enabled.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/results/project2/reeval/staged_e2e/summary.json)

4. [Lee, J. H. Staged policy, evaluation criteria and physical deployment notes.](https://github.com/physical-ai-robot-learning/rebot-cube-grasping/blob/main/EXPERIMENTS.md)

5. [Isaac Lab contributors. Isaac Lab robot learning framework.](https://github.com/isaac-sim/IsaacLab)
