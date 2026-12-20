# Tabby Senses  ·  When should a robot distrust its own joints?

**[Replay the first warnings tick by tick](https://himanshu748.github.io/tabpfn-workshop/tabby/#lab)** · Interactive replay using recorded results. No API key required.

A parcel sorter has two encoders per joint. The primary is precise until it fails. The backup has backlash and flex. Switching too early can spoil a delivery. Waiting too long can send the arm to the wrong shelf.

**[Watch the 26-second comparison](https://himanshu748.github.io/tabpfn-workshop/tabby/)** · [Decision loop](tabby_senses/sim.py) · [Replay inputs](decisions/) · [Door 17](https://platform.priorlabs.ai/advent/day/17)

![A stuck pan encoder sends the left arm off course. On the right, TabPFN triggers a switch to backup.](media/failover.gif)

**TabPFN switched earlier than a tuned threshold in all 22 slow-drift faults.** The median lead was 1.90 simulated seconds. Across 240 placements, the share within 1 mm rose from 89.58% to 95.83%. Neither detector made a false switch in this scenario.

## How it works

The MuJoCo UR5e usually has servos that can see the true joint angles. Here torque control uses the measured angles, so a bad reading changes the trajectory. Every 100 ms, the detector sees a half-second history summarized by joint, including disagreement between encoders, motor torque, velocity and tracking error. All joints are scored in one batch. Two consecutive scores of at least 0.5 switch that joint to the backup for the rest of the episode.

The original API experiment used 1,024 context rows sampled from 120 training episodes (seed 100). The threshold baseline tunes residual and jump cutoffs on the same context. Each test episode has eight placements. Error is evaluated at the parcel ends, so wrist rotation matters too.

## Where it works and where it falls short

| Scenario | Detector | Faults caught | Median delay (s) | Mean error (mm) | False switches |
|---|---|---:|---:|---:|---:|
| Slow drift | No switch | 0/22 | — | 3.076 | 0 |
| Slow drift | Threshold | 22/22 | 2.139 | 0.449 | 0 |
| Slow drift | LightGBM | 22/22 | 1.015 | 1.346 | 1 |
| Slow drift | TabPFN | 22/22 | 0.353 | 0.282 | 0 |
| Mixed | No switch | 0/31 | — | 94.966 | 0 |
| Mixed | Threshold | 31/31 | 0.229 | 1.4 | 0 |
| Mixed | LightGBM | 31/31 | 0.214 | 1.191 | 1 |
| Mixed | TabPFN | 31/31 | 0.176 | 1.526 | 1 |

On mixed faults the threshold rule made fewer false switches and LightGBM had the lowest mean error among these detectors. The simulation pauses for inference. This experiment does not establish real-time performance on hardware.

Slow drift used 30 episodes (seed 400), including eight healthy arms. In 40 mixed episodes (seed 200), TabPFN switched earlier on 15 faults and tied on 16. One false switch and a worse mean error make the simpler rule attractive here. Faults only affect the primary sensor. The backup is imperfect but never fails in this simulator.

The paired analysis subtracts each TabPFN delay from the threshold delay for the same fault. The 95% percentile bootstrap interval for the median lead is 1.50–2.95 s for drift and 0–0.20 s for mixed faults (10,000 resamples, seed 17). These intervals describe variation within these simulated cases only.

## Reproduce without an API key

From the repository root on Linux with Python 3.12, run these commands. The final command takes several minutes on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash replay.sh
```

Replay regenerates the training set, feeds binary TabPFN flags (one bit per joint per tick, thresholded at 0.5) back into the simulation, refits the threshold baseline and verifies both scenarios against the table above. It pairs episodes by injected fault and checks aggregate delay, placement error, catches and false switches. Keep the original seeds and episode ordering for replay. New trajectories require fresh predictions.

## Optional fresh inference

Install `tabpfn-client>=0.11` and set TABPFN_TOKEN privately. After collecting training data, obtain a quote with the command below. The client uses the service default classifier, which can change. 

```bash
export PYTHONPATH=.
python scripts/evaluate.py tabpfn --context 1024 --episodes 30 --seed 400 --scenario creep --tag creep --out-dir replay --estimate-only
```

For a paid run replace `--estimate-only` with `--max-estimated-tokens N` using a limit you approve. The limit checks the quote only. To rerun LightGBM, install lightgbm, use mode `lightgbm` and omit the estimate flag.

## Model attribution

The UR5e physics model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e). See the [model license](assets/universal_robots_ur5e/LICENSE). This replay copy omits cosmetic meshes. The demo uses the fully rendered model. The simulation has no physical hardware validation.
