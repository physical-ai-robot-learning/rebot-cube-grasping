# Can a reBot arm tell when a cube is within grasp?

I trained a search policy and a Cartesian approach policy for a single reBot B601-DM in Isaac Lab. Across a 400-position grid, the arm brought its jaws within 7 cm of the cube in **292 episodes**, but the trigger based on wrist-image alignment, cube size and jaw height fired in **zero**. This experiment isolates a practical problem in learned grasping. The arm can get close without reaching a pose from which its own sensors tell it to close. [Technical report (PDF)](report/report_en.pdf) · [Per-episode records](results/project2/reeval/)

![Front and wrist views from selected reBot approaches to a cube in simulation](media/project2/hero_s4_rollouts_e3712k_2026-11-02.gif)

Four selected simulated approaches. Each rollout ends when the simulator measures a close approach. The frames show what the front and wrist detectors saw. [Recording details](media/README.md)

## Where the pick stopped

| Simulated evaluation | Cube found and centered | Jaws within 7 cm | Sensor trigger |
|---|---:|---:|---:|
| [Repeated bench](results/project2/reeval/bench86/summary.json) | 159/160 | 141/160 | 0/160 |
| [Spatial grid](results/project2/reeval/grid400/summary.json) | 394/400 | 292/400 | 0/400 |
| [Grasp enabled](results/project2/reeval/staged_e2e/summary.json) | 84/86 | Unmeasured | 0/86 |

I froze the learned search policy, trained a second policy to approach the detected cube and tested both with the same checkpoint pair. The first two evaluations could end when the simulator's true cube position met the distance threshold. The third allowed grasp and lift to run after the sensor trigger. No episode reached that stage. [Protocol and original bench logs](results/project2/README.md)

## Physical robot

Earlier camera-student and residual-policy transfers failed on the physical arm. A separate controller combining perception, inverse kinematics and a state machine lifted a cube in the operator's notes. Trial counts and video for that lift are unavailable. [Hardware observations](EXPERIMENTS.md#52-part-2--moving-rl-to-the-hardware-failed) · [Simulation versions](docs/simulation_versions.md)

<a name="3-code-availability"></a>
## Code availability

The public release contains the report, evaluation records and media. Research access to the implementation can be requested through a repository issue. [Detailed experiments](EXPERIMENTS.md) · [Third-party credits](docs/third_party.md) · [License](LICENSE) · [Citation](CITATION.cff)

<a name="1-status-at-a-glance"></a>
<a name="2-what-is-in-this-repository"></a>
<a name="4-method-notes"></a>
<a name="5-results"></a>
<a name="51-part-1--how-far-staged-rl-got-in-simulation"></a>
<a name="52-part-2--moving-rl-to-the-hardware-failed"></a>
<a name="53-part-3--the-perception--ik--state-machine-path-worked-on-hardware-notes-only"></a>
<a name="6-limitations-what-this-repository-does-not-show"></a>
<a name="7-overview-and-history"></a>
<a name="8-hardware-and-attribution"></a>
<a name="9-license-and-citation"></a>
<a name="current-vs-superseded"></a>
[Section-by-section experiment notes](EXPERIMENTS.md)
