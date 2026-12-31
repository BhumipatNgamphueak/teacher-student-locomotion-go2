# Teacher-Student Locomotion on Unitree Go2: RMA and CTS Against a PPO Baseline

Can a quadruped learn to sense changes in friction, mass or motor strength from its joint history alone? This project trains three locomotion policies in Isaac Lab under the same rewards and domain randomization, then tests them outside the training range and in a second simulator, MuJoCo.

Individual course project (FRA 503 Deep Reinforcement Learning, FIBO, KMUTT, April to June 2026). I implemented the methods by following [RMA (Kumar et al., RSS 2021)](https://arxiv.org/abs/2107.04034) and [CTS (Wang et al., 2024)](https://arxiv.org/abs/2405.10830). Simulation only.

![Survival of the three policies in Isaac Lab and MuJoCo](docs/survival_summary.png)

## Main findings

1. **CTS had the highest survival with pushes in the training simulator.** With randomization twice as wide as in training, it survived 86.7% of episodes, against 73.3% for the baseline and 23.3% for RMA.
2. **That advantage did not carry over to MuJoCo.** At 2× randomization the plain baseline survived 90.0% and CTS 73.3%.
3. **Survival alone can mislead.** RMA "survived" every MuJoCo episode because it stood almost still. Its velocity error was 0.50 m/s for a 0.5 m/s command.

## Problem

In simulation, a policy can be given the true friction, mass and motor strength. On a robot it can't. Teacher-student methods train a teacher that sees these privileged values, and a student that must estimate them from its own sensing history. I wanted to know whether that extra machinery beats a plain policy trained with the same randomization, once the dynamics go beyond the training range or the simulator changes.

## Scope

- **Included:** one robot (Go2), flat ground, three methods with the same rewards and randomization, two simulators, with and without pushes in Isaac Lab.
- **Not included:** real-robot tests, repeated training seeds, or a tuned reproduction of the RMA and CTS papers. The weak RMA result describes my implementation, not the published method.

## Methods

| Method | What the policy sees when deployed | How it learns |
|---|---|---|
| **Baseline** | Current joint and body sensing (37 values) | PPO |
| **RMA** | Current sensing plus a latent estimated from history | Two stages: a teacher learns with 26 privileged physics values, then a separate module learns to estimate the teacher's latent from history |
| **CTS** | Current sensing plus a latent estimated from 50 steps of history | One stage: teacher (75% of environments) and student (25%) train together and share one policy |

**CTS in one picture.** During training the teacher reads the true physics, and the student learns to produce the same 8-value summary from joint history. On deployment only the student path is used.

```mermaid
flowchart LR
    P["26 privileged values<br/>friction, mass, motor strength"] --> TE["Teacher encoder<br/>MLP"]
    H["50 steps of history<br/>37 values each"] --> SE["Student encoder<br/>1D CNN"]
    TE --> ZT["Teacher latent, 8 values"]
    SE --> ZS["Student latent, 8 values"]
    ZS -.->|"trained to match"| ZT
    ZT -->|"75% of environments"| PI["Shared policy"]
    ZS -->|"25% of environments,<br/>and deployment"| PI
    O["Current sensing<br/>37 values"] --> PI
    PI --> A["12 joint targets"]
```

**What was randomized**

| | Training range (1×) | Test range (2×) |
|---|---|---|
| Friction | 0.30 to 1.70 | 0.01 to 2.40 |
| Base mass | ×0.85 to 1.15 | ×0.70 to 1.30 |
| Base inertia | ×0.70 to 1.30 | ×0.40 to 1.60 |
| Center of mass offset | ±0.08 m | ±0.16 m |
| Motor stiffness (Kp) | ×0.70 to 1.30 | ×0.40 to 1.60 |
| Motor damping (Kd) | ×0.65 to 1.35 | ×0.30 to 1.70 |
| Action delay | 0 to 30 ms | 0 to 45 ms |

## Results

All policies were trained for 25,000 PPO iterations and transferred without fine-tuning. "1×" is the training randomization and "2×" is twice as wide.

| | Baseline | RMA | CTS |
|---|---:|---:|---:|
| Isaac Lab with pushes, survival 1× / 2× (%) | 100 / 73.3 | 80.0 / 23.3 | **100 / 86.7** |
| Isaac Lab with pushes, velocity error 1× / 2× (m/s) | 0.144 / 0.239 | 0.201 / 0.259 | **0.130 / 0.157** |
| Isaac Lab without pushes, survival 1× / 2× (%) | **100 / 93.3** | 100 / 60.0 | 100 / 86.7 |
| MuJoCo without pushes, survival 1× / 2× (%) | **100 / 90.0** | 100 / 100 (standing still) | 100 / 73.3 |

These are the results of my final course presentation (May 25, 2026). The MuJoCo row is in [`sim2sim_report_v2_matched.txt`](results/sim2sim_report_v2_matched.txt) (30 episodes per condition). Other tables, figures and logs in `results/` and `logs/` come from other training runs or test conditions, so their numbers differ.

**How sure are these numbers?** With 30 episodes, one episode is worth 3.3 points. CTS against the baseline at 2× is 26 against 22 episodes in Isaac Lab, and 22 against 27 in MuJoCo. Neither gap is statistically significant (Fisher's exact test, p = 0.33 and p = 0.18). RMA's drop at 2× with pushes is clear (7 of 30, p < 0.001 against the baseline). Each method has one trained policy here, so differences between training seeds are not measured.

## Code guide

| Part | Where |
|---|---|
| CTS network and training loop | [`tasks/cts/`](source/cts_rma_project/cts_rma_project/tasks/cts) |
| RMA teacher, adaptation module and training | [`tasks/rma/`](source/cts_rma_project/cts_rma_project/tasks/rma) |
| Shared rewards and domain randomization | [`shared_env_cfg.py`](source/cts_rma_project/cts_rma_project/tasks/shared/shared_env_cfg.py) |
| Isaac Lab out-of-distribution evaluation | [`eval_ood_go2.py`](scripts/eval_ood_go2.py) |
| MuJoCo evaluation | [`sim2sim_go2.py`](scripts/sim2sim/sim2sim_go2.py) |
| Earlier single-leg study | [`tasks/one_leg/`](source/cts_rma_project/cts_rma_project/tasks/one_leg) |

## Run it

Install [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) 2.x, then:

```bash
git clone https://github.com/BhumipatNgamphueak/teacher-student-locomotion-go2.git
cd teacher-student-locomotion-go2
conda activate env_isaaclab
export ISAACLAB=/path/to/IsaacLab/isaaclab.sh

$ISAACLAB -p -m pip install -e source/cts_rma_project
git clone https://github.com/google-deepmind/mujoco_menagerie.git   # for the MuJoCo test
```

Checkpoints are stored with Git LFS, so run `git lfs pull` if you want them.

**Train**

```bash
$ISAACLAB -p scripts/baseline/train.py --max_iterations 25000 --headless
$ISAACLAB -p scripts/cts/train.py --max_iterations 25000 --headless
$ISAACLAB -p scripts/rma/train_phase1.py --max_iterations 25000 --headless
$ISAACLAB -p scripts/rma/train_phase2.py --checkpoint logs/rma/<run>/model_final.pt --headless
```

**Evaluate**

```bash
# Isaac Lab: flat ground, pushes on, randomization twice as wide
$ISAACLAB -p scripts/eval_ood_go2.py --method cts \
    --checkpoint logs/cts/<run>/model_final.pt \
    --dr_scale 2.0 --no_terrain --no_impulse --headless

# MuJoCo
python scripts/sim2sim/sim2sim_go2.py --method cts \
    --checkpoint logs/cts/<run>/model_final.pt --dr_scale 2.0
```

For RMA, also pass the adaptation module to the Isaac Lab evaluation with `--adapt_module`.

## Open question

These results do not show why CTS lost its advantage in MuJoCo. Measuring how well the student recovers the teacher's latent there would tell whether the estimator or the policy is at fault. I did not run that test in this project.

## References

1. A. Kumar, Z. Fu, D. Pathak, J. Malik. [RMA: Rapid Motor Adaptation for Legged Robots](https://arxiv.org/abs/2107.04034). RSS 2021.
2. H. Wang et al. [CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion](https://arxiv.org/abs/2405.10830). 2024.
3. J. Schulman et al. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). 2017.
4. J. Tobin et al. [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907). 2017.
5. M. Mittal et al. [Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments](https://arxiv.org/abs/2301.04195). 2023. The basis of Isaac Lab.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
