# Can a reBot arm tell when a cube is within grasp?

Can a robot tell when it is close enough to grasp? I trained separate search and approach policies for a reBot B601-DM in Isaac Lab, then compared two events in the same rollout: a 7 cm approach measured from simulator state and permission to close based on the arm’s observable signals. The two events disagreed on 292 of 400 grid placements. [Sensor-observable grasp readiness (PDF)](report/report_en.pdf) · [Grid episode records](results/project2/reeval/grid400/episodes.csv)

![Front and wrist views from selected reBot approaches to a cube in simulation](media/project2/hero_s4_rollouts_e3712k_2026-11-02.gif)

Four selected simulated approaches. Each rollout ends when the simulator measures a close approach. The frames show what the front and wrist detectors saw. [Recording details](media/README.md)

<a id="research-progression"></a>
## The experiment that located the failure

I converted the reBot model for simulation, trained a search controller, froze it, and trained a Cartesian approach controller using detections and proprioception. Across the 400-cell grid, search handed over in 394 episodes. The jaws came within 7 cm in 292, and the image-centering, apparent-area and jaw-height checks jointly authorized closure in zero. [Simulation configurations](docs/simulation_versions.md) · [Stage definitions](results/project2/README.md)

An early stop at 7 cm could have hidden a later grasp. I therefore tested the same checkpoints in a separate 86-case run with the grasp rule enabled and the distance stop disabled. Search handed over in 84 cases, yet closure still never started. That experiment locates the block before the lift rule. [Extended-run results](results/project2/reeval/staged_e2e/summary.json) · [Reproduce the stage counts](report/reproduce_tables.py)

**Physical arm.** I tested earlier camera-student and residual controllers on hardware and documented their failure modes. A separate calibrated perception–IK controller lifted the cube in my recorded observations. Those sessions had no counted series. [Camera transfer experiment](docs/stage_2026-06_teacher_student.md) · [Hardware observations and provenance](EXPERIMENTS.md)

I checked whether the grid result could be explained by sampling different x coordinates. At each of the 20 x values, there were more geometric reaches in the five lowest y placements than in the five highest, by two to five reaches. Yaw and wrist initialization also varied. [Public grid rows](results/project2/reeval/grid400/episodes.csv) · [Reproduce the comparison](report/reproduce_tables.py)

### Did disabling the distance stop help on familiar placements?

**20 December 2026 · Matched simulation records.** I joined all 86 starting conditions across two protocols by case, seed, cube position, yaw and initial wrist setting. The benchmark revisited some placements. I grouped them by how often the 7 cm criterion was met, then checked the corresponding extended episode with the distance stop disabled.

| Geometric reach in benchmark | Placements | Reaches / visits | Extended handovers | Extended grasp triggers |
|---|---:|---:|---:|---:|
| Every recorded visit | 68 | 137/137 | 68/68 | 0/68 |
| Some visits | 4 | 4/8 | 4/4 | 0/4 |
| No visit | 14 | 0/15 | 12/14 | 0/14 |

All 68 placements in the first row progressed from search to approach in the extended run. None triggered closure. This narrows the next measurement to the approach phase. Geometric reach was unmeasured in the extended protocol, so I cannot tell whether the arm stopped reaching the cube or reached it without satisfying the visual and height conditions. The next replay should log distance, both image tests and height on the same control ticks.

Run `python3 report/match_placements.py` from the repository root. [Join and validation](report/match_placements.py) · [160 benchmark episodes](results/project2/reeval/bench86/episodes.csv) · [86 extended episodes](results/project2/reeval/staged_e2e/episodes.csv)

## Reading guide

[Status at a glance](#status-at-a-glance) · [Method notes](#method-notes) · [Results](#results) · [Limitations (what this repository does NOT show)](#limitations-what-this-repository-does-not-show) · [Overview and history](#overview-and-history)

[Hardware and attribution](#hardware-and-attribution) · [What is in this repository](#what-is-in-this-repository) · [Code availability](#code-availability) · [License and citation](#license-and-citation)

<a name="1-status-at-a-glance"></a>
## Status at a glance

| | What | Measured how | Not shown |
|---|---|---|---|
| **Works in simulation** | search and the geometric approach of the staged policy | 120 logged benches of 2026-08-02/03 and a seeded re-evaluation of 2026-11-02 with per-episode CSVs ([§5.1](#part-1--how-far-staged-rl-got-in-simulation)) | — |
| **Does not work in simulation** | the **deployable gate**: 0.0 % in all 120 benches and in every re-evaluation run | same | grasp and lift were never exercised: the rule grasp starts only after the deployable gate holds |
| **RL on the real robot** | **failed** (June camera student; July residual SAC) | the author's notes ([§5.2](#part-2--moving-rl-to-the-hardware-failed)) | no RL policy was shown working on hardware |
| **Perception + IK + state machine on the real robot** | real-robot execution of reach → grasp → lift recorded in the author's notes | notes only ([§5.3](#part-3--the-perception--ik--state-machine-path-worked-on-hardware-notes-only)) | no trial counts, no success rate, no video |

<a name="4-method-notes"></a>
## Method notes

* **Observations (Project 2):** front and wrist cube detections (centre, area fraction, visibility), cube yaw
  (sin, cos), a front-camera aim token, and proprioception. There are no raw pixels and no privileged state
  (`NO_PRIV=1`). The tokens are fused by cross-attention (`nets.py`).
* **Actions:** search moves the arm toward a view of the cube. Approach outputs Cartesian deltas solved by
  differential IK (`APP_NO_YAW=1`: x, y, descend, pitch). Grasp and lift are a rule with policy-chosen parameters.
* **Learning:** C51 critic with 101 atoms; deterministic actions in benches and sweeps; spawn curriculum over a
  10×10 cell grid during training.
* **Pipeline (training and benches):** the search policy (run 8951) was trained first and then loaded frozen while
  the approach was trained (`det_TP304_refac_smoke9t`) with 256 parallel environments, 128 gradient updates per
  iteration, batch 512, discount 0.97 and a critic support of [-20, 400]. The benches ran the same trainer in eval mode
  with 32 environments and without domain randomisation.

<a name="5-results"></a>
## Results

<a name="51-part-1--how-far-staged-rl-got-in-simulation"></a>
### Part 1 — how far staged RL got in simulation

![Project 2 benches and sweeps](media/project2/project2_log_curves.png)

*Left: 120 fixed eval-set benches of successive approach checkpoints (2026-08-02/03). The search stage and the
privileged reach criterion (true jaw-to-cube distance below 0.07 m) are high. The **deployable success gate stays at
0.0 % in every bench**. Right: curriculum sweeps of training run 8953 under its privileged distance gate. Every
number is rebuilt from the raw logs by the log parser.*

**Simulation version.** The latest version actually used (S4, July–August) is the author's reBot model (OURS) in the
LeIsaac LiftCube scene with a single cube, the July environment code and the calibrated wrist camera. The vendor
model (OFFICIAL) was set up but not used for any logged run ([simulation versions](docs/simulation_versions.md)).
The rollout videos of the June teacher show an earlier version (S1); they are on the
[earlier-stage page](docs/stage_2026-06_teacher_student.md).

All rates are fractions of eval cells or sweep cells. Each is reported with its stage, success criterion, date and
source file. Criteria, from the trainer code and the configuration files:

| Criterion | Meaning |
|---|---|
| **search** | the episode reached the APPROACH phase, i.e. the search policy handed over a cube seen and centred in the wrist camera |
| **privileged reach** | the true 3-D distance from jaw mouth to cube fell below a threshold. In the benches the threshold is 0.07 m, held 1 frame (`configs/project2_bench_2026-08-03.env`). This needs the simulator's true cube position, so it cannot be checked on the robot |
| **deployable gate** | wrist-image centring + jaw-mouth height + cube area fraction, all measurable on the robot |

| Stage | Criterion | Result | Date | Source |
|---|---|---|---|---|
| search | search | 92.1–99.4 % over 120 benches | 2026-08-02/03 | `results/project2/bench_daemon.log` |
| approach | privileged reach (< 0.07 m) | 84.0–95.2 % over 120 benches | 2026-08-02/03 | same |
| approach | **deployable gate** | **0.0 % in all 120 benches** | 2026-08-02/03 | same |
| search + approach, checkpoints in this repository | search / privileged reach / deployable | 97.8 % / 89.9 % / 0.0 % on 86 cells (bench of approach checkpoint 3,712k) | 2026-08-03 | same |
| approach (training run 8953, curriculum sweeps) | privileged distance gate | 71–81 % across 36 sweeps (max 81 % at 1,101k steps), search 97–100 % | about 07-31 → 08-01 (log has times, no dates) | `results/project2/ntfy_poller.log` |
| search (training run 8951) | search | 95–100 % over 61 sweeps | same period | same |
| **re-evaluation A** (replica of the 08-03 bench: 86 cells, cases revisited, 160 episodes, seed 0) | search / privileged reach (< 0.07 m) / deployable gate | 99.4 % (96.5–99.9) / 88.1 % (82.2–92.3) / **0.0 % (0.0–2.3)** | 2026-11-02 | `results/project2/reeval/bench86/` |
| **re-evaluation B** (400-case 20×20 grid, one episode per case, seed 0) | search / privileged reach (< 0.07 m) / deployable gate | 98.5 % (96.8–99.3) / 73.0 % (68.5–77.1) / **0.0 % (0.0–0.9)** | 2026-11-02 | `results/project2/reeval/grid400/` |
| **re-evaluation C** (experimental end-to-end: grasp/lift rule on, episodes not ended at the reach; 86 cells, 86 episodes, seed 0) | search / lift | 97.7 % (91.9–99.4) / **0.0 % (0.0–4.3)**; privileged reach not measured in this run | 2026-11-02 | `results/project2/reeval/staged_e2e/` |

Re-evaluation rates are over episodes, with Wilson 95 % intervals in parentheses. All three runs used the included
checkpoint pair, the bench configuration and seed 0, and ran on 2026-11-02 in simulation S4 as one job on the
second workstation (`scripts/eval/project2_eval.sh A B C`). They have per-episode CSVs. Run A reproduces the
logged bench of 08-03 (search 97.8 %, privileged 89.9 %, deployable 0.0 %) within its intervals. **Run C cannot
test grasping**: the rule grasp starts only after the deployable gate holds, which never happens, so its lift rate
of 0.0 % says nothing about the grasp/lift rule itself. It also measures no privileged reach, because the reach
threshold is switched off so that episodes run to the end.

![bench heatmap](media/project2/bench_heatmap_e3712k_2026-08-03.png)

*Per-cell results of the bench of the included checkpoints. Each grid is lateral position × forward distance, far
cells at the top; dark cells were not evaluated. Deployable gate (all red), privileged reach, search.*

![OFFICIAL robot model in simulation](media/project2/sim_official_model_views_2026-07-23.png)

*Simulation views of the OFFICIAL (vendor USD) robot model used when calibrating its cameras (front, side, wrist;
the yellow sphere marks the camera aim), 2026-07-23. Simulation only.*

What this shows: the search and the geometric approach were learned in simulation. The approach does not satisfy the
gate a real robot could check, so the trained policy never reaches a state from which the rule grasp would start.
Grasp and lift were not part of these benches.

<a name="52-part-2--moving-rl-to-the-hardware-failed"></a>
### Part 2 — moving RL to the hardware failed

| When | What ran on the real arm | Recorded outcome | Recorded cause | Source |
|---|---|---|---|---|
| 2026-06-10/11 | camera-based DAgger student (earlier stage) | did not work: actions collapsed or saturated | camera input out of distribution: 16:9 frames squashed to a square, glare, a different background; the wrist-camera view differed from simulation; the start pose did not match the simulated REST pose | [June deploy guide](docs/deploy/DEPLOY_GUIDE.md), commit messages, notes outside this repository |
| 2026-07-13 | residual SAC on top of a rule reach ("hover07e") | failed at the run gate: the arm rose instead of descending | observations out of distribution; the residual accumulated until the joint limits | author's hand-off note 20 |
| Project 2 policies | — | no real-robot run found | — | — |

<a name="53-part-3--the-perception--ik--state-machine-path-worked-on-hardware-notes-only"></a>
### Part 3 — the perception + IK + state-machine path worked on hardware (notes only)

| When | Recorded in the author's notes | Source |
|---|---|---|
| 2026-07-07 | a full real-robot pick (reach → grasp → lift) confirmed to work | author's hand-off note 14 |
| 2026-07-13/14 | grasp and lift succeeded after re-verifying a forward-kinematics height correction (cube lifted off the table) | author's hand-off note 22 |
| 2026-07-23 | automatic grasp cycle succeeded on a cube at an arbitrary angle, after fixing a joint-calibration file that was no longer loaded | author's hand-off note 33 |
| 2026-07-23 | RL removed from that code base: the project became perception + IK + state machine only | author's hand-off note 34 |

There are no trial counts, no success rate and no video. The notes list a repeatability sweep over cube positions and
angles as still open.

<a name="6-limitations-what-this-repository-does-not-show"></a>
## Limitations (what this repository does NOT show)

* **No RL policy was shown working on the hardware.** The real-robot successes come from the rule / IK pipeline, and
  they are recorded in the author's notes without counts or video.
* **No successful sim-to-real transfer of a learned policy**, in either stage.
* **In simulation the deployable success gate was 0.0 % in all 120 benches.** The high rates use the search
  criterion or a privileged distance that only the simulator knows.
* **No end-to-end (grasp + lift) success in simulation.** The benches end at the reach. The end-to-end re-evaluation
  (run C) measured lift 0.0 % over 86 episodes, but the grasp rule is only triggered through the deployable gate,
  which no episode met, so the grasp/lift rule itself was never exercised.
* **The August numbers come from aggregate logs.** The two logs aggregate per bench or per sweep, July training
  logs are no longer on the cluster, and the sweep log carries no dates. Only the 2026-11-02 re-evaluation has
  per-episode files.
* **The sweep criterion changed between runs.** All training entrypoints used the privileged gate for sweeps, with a
  distance threshold of 0.07–0.14 m depending on the run's configuration file. The threshold is not printed per sweep.
* **The real-robot code is a record, not runnable.** Files with lines by a colleague (IK engine, constants, scene
  set-up) are excluded ([provenance §10](docs/provenance.md#10-real-robot-code-july-blame-at-7f36e69)).
* **Not reproducible end to end from this repository alone.** Isaac Sim / Isaac Lab, the LeIsaac fork with the reBot
  configuration, the robot assets and the YOLO-OBB cube detector weights (188 MB) are not included.

<a name="7-overview-and-history"></a>
## Overview and history

**Research question.** *Can a cube-grasping skill be learned in simulation from detection-level observations that
also exist on the real robot, and what actually works when it meets the hardware?*

| Part | Period | What | Code (not public) | Evidence in this repository |
|---|---|---|---|---|
| Earlier stage | 2026-06-08 → 06-12 | privileged-state C51-SAC teacher → DAgger camera students; first real-robot attempt | `src/rebot_teacher_student/` | commit-recorded numbers only ([details](docs/stage_2026-06_teacher_student.md)) |
| **1. RL in simulation** | 2026-07-14 → 08-12 | staged DET-xattn C51-SAC (search → approach, rule grasp/lift); OURS (converted URDF) and OFFICIAL (vendor USD) robot models | `src/rebot_grasp_rl/` | raw bench and sweep logs, 124 heatmaps |
| **2. RL on hardware** | 2026-06-10/11, 2026-07-13 | camera student and residual SAC run on the real arm | `src/rebot_teacher_student/deploy/`, notes | author's notes; **failed** |
| **3. Rule / IK on hardware** | 2026-07-06 → 07-24 | detection → 3-D cube estimate → IK approach → state-machine grasp and lift | `archive/real_robot_july/` (record only) | author's notes; **worked, uncounted** |

### Current vs. superseded


| Current | Superseded |
|---|---|
| Project 2 staged DET-xattn C51-SAC (`src/rebot_grasp_rl/`) | June privileged-state teacher → DAgger students (`src/rebot_teacher_student/`) |
| perception + IK + state machine on hardware (July record) | residual SAC on hardware (failed 07-13); June camera student on hardware (failed) |
| trainer copy of 2026-08-02 15:39 (the one the benches ran) | copies of 07-23 and 08-01/02 kept on the training machines ([provenance §9](docs/provenance.md#9-july--august-2026-sources)) |

<a name="8-hardware-and-attribution"></a>
## Hardware and attribution

* **Robot:** reBot B601-DM (Seeed Studio): 6 joints and a parallel gripper; Damiao motors. Cameras: a fixed front
  camera and a wrist camera (Logitech C922). Two robot models in simulation: OURS (the author's URDF→USD conversion)
  and OFFICIAL (Seeed's `reBot-Isaacsim` USD, MIT). Neither is redistributed.
* **Software:** NVIDIA Isaac Sim / Isaac Lab; LeIsaac (Apache-2.0); C51-SAC after Squint (MIT); YOLO-OBB detector
  trained with Ultralytics (AGPL-3.0, installed, not included); OWLv2 open-vocabulary detection in the July deploy.
* **Authorship:** the implementation described here was developed by the author; third-party components and contributions
  are identified in the [provenance](docs/provenance.md) and [third-party](docs/third_party.md) documents. Files of the residual-pick repository with lines by a colleague are
  excluded by `git blame` ([provenance](docs/provenance.md)). Files shared with the author's earlier SO-101 project
  were removed from the code version, except one configuration file.

<a name="2-what-is-in-this-repository"></a>
## What is in this repository

* [`README.md`](README.md): this page.
* [`report/report_en.pdf`](report/report_en.pdf): the technical report, the whole story in one document ([`report/README.md`](report/README.md)).
* [`media/`](media/README.md): GIFs, figures and rollout clips used here, with their sources.
* [`docs/`](docs/): claims audit, provenance, third-party notices, simulation versions, the June stage and the June deploy guide.
* [`results/project2/`](results/project2/README.md): raw bench and sweep logs, parsed tables, heatmaps, and the per-episode CSVs and summaries of the seeded re-evaluation.
* [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`LICENSES/`](LICENSES/), [`CITATION.cff`](CITATION.cff).

<a name="3-code-availability"></a>
## Code availability

The [episode analysis script](report/reproduce_tables.py) runs on the public CSVs. The private implementation comprises the Isaac Lab environment, the staged C51-SAC
trainer (search → approach), the June teacher–student pipeline with its deploy loops, and the evaluation and
re-evaluation tools. Research access may be considered upon reasonable request (please open an issue in this repository).

Every number in the previous technical report was checked by a script against the repository file it is taken from; that
script is part of the non-public code. Where this page or the documents name a code path, a configuration
file or the included checkpoints, that file belongs to the code release, not to this repository.

<a name="9-license-and-citation"></a>
## License and citation

Licence: [PolyForm Noncommercial 1.0.0](LICENSE) for the documentation, report, media and results here. Credits: [`NOTICE`](NOTICE), [`LICENSES/`](LICENSES/). To cite, use [`CITATION.cff`](CITATION.cff).
