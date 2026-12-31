# Teacher-Student Locomotion on Unitree Go2: RMA and CTS Against a PPO Baseline

Can a robot dog sense a change in friction, mass or motor strength from its joint history alone? I trained three walking policies in Isaac Lab, then tested them outside their training range and in a second simulator, MuJoCo.

Individual course project (FRA 503 Deep Reinforcement Learning, FIBO, KMUTT, April to June 2026). I implemented the methods by following [RMA (Kumar et al., RSS 2021)](https://arxiv.org/abs/2107.04034) and [CTS (Wang et al., 2024)](https://arxiv.org/abs/2405.10830). Simulation only.

![Survival of the three policies in Isaac Lab and MuJoCo](docs/survival_summary.png)

**Jump to:** [Problem](#problem) · [Methods](#methods) · [Results](#results) · [Limits](#limits) · [Code](#code-guide) · [Run it](#run-it) · [References](#references)

## In short

- **Compared:** a plain PPO policy (baseline) with two teacher-student methods, RMA and CTS, under the same rewards and randomization.
- **In the training simulator, CTS survived most often under pushes:** 86.7% of episodes, against 73.3% for the baseline and 23.3% for RMA, with physics randomized twice as widely as in training (2×).
- **In MuJoCo the order reversed:** the baseline survived 90.0% and CTS 73.3% at 2×. CTS still walked further, but less smoothly.
- **Survival alone can mislead:** RMA "survived" every MuJoCo episode because it stood almost still.
- **Not proven:** with 30 episodes per test, neither gap between CTS and the baseline is statistically significant.

## Problem

In simulation, a policy can be given the true friction, mass and motor strength. On a robot it can't. Teacher-student methods train a teacher that sees these privileged values, and a student that must estimate them from its own sensing history. I wanted to know whether that extra machinery beats a plain policy trained with the same randomization, once the dynamics go beyond the training range or the simulator changes.

**Scope:** one robot (Go2) on flat ground, three methods, two simulators. There are no real-robot tests and no repeated training seeds. RMA and CTS are my own versions, not tuned reproductions of the papers.

## Methods

| Method | What the policy sees when deployed | How it learns |
|---|---|---|
| **Baseline** | Current joint and body sensing (37 values) | PPO |
| **RMA** | Current sensing plus a latent estimated from history | Two stages: a teacher learns with 26 privileged physics values, then a separate module learns to estimate the teacher's latent from history |
| **CTS** | Current sensing plus a latent estimated from 50 steps of history | One stage: teacher (75% of environments) and student (25%) train together and share one policy |

### CTS architecture

Teacher and student train at the same time. PPO updates the teacher encoder, the policy and the critic. The student encoder learns only by matching the teacher's latent, with no gradient flowing back to the teacher.

```mermaid
flowchart LR
    P["26 privileged values"] --> TE["Teacher encoder<br/>MLP 256, 128"]
    H["50 steps of history<br/>37 values each"] --> SE["Student encoder<br/>1D CNN, 3 layers"]
    O["Current sensing<br/>37 values"] --> PI
    O --> CV
    TE --> ZT["Teacher latent<br/>8 values"]
    SE --> ZS["Student latent<br/>8 values"]
    ZT -->|"75% of environments"| PI["Shared policy"]
    ZS -->|"25% of environments,<br/>and deployment"| PI
    ZT --> CV["Critic<br/>training only"]
    ZS -.->|"MSE loss, updates<br/>only the student"| ZT
    PI --> A["12 joint targets, 50 Hz"]
    CV -.->|"PPO"| PI
```

### RMA architecture

The two stages run one after the other. The policy is frozen in stage 2.

```mermaid
flowchart LR
    subgraph S1["Stage 1: PPO"]
        direction LR
        P1["26 privileged values"] --> EN["Encoder<br/>MLP 256, 128"] --> Z["Latent z<br/>8 values"] --> PO["Policy"]
        O1["Current sensing"] --> PO
    end
    subgraph S2["Stage 2: supervised learning"]
        direction LR
        H2["50 steps of<br/>sensing and actions"] --> AD["Adaptation module<br/>MLP and 1D CNN"] --> ZH["Estimated latent"]
    end
    ZH -.->|"MSE loss"| Z
    ZH -->|"replaces z<br/>at deployment"| PO
    PO --> A["12 joint targets, 50 Hz"]
```

<details>
<summary><b>Network sizes and the exact inputs</b></summary>

The baseline's actor and critic, the shared policy and both critics are MLPs with 512, 256 and 128 units. The 37 values are joint positions (12), joint velocities (12), body angular velocity (3), gravity direction (3), velocity command (3) and foot contacts (4). The 26 privileged values are 16 about the dynamics (friction, restitution, mass, center of mass, inertia, motor gains, delay) and 10 about contact forces, contacts and joint torques.

</details>

<details>
<summary><b>How this differs from the CTS paper</b></summary>

The paper splits the environments evenly between teacher and student, uses MLP encoders and a 32-value normalized latent, and tests on real robots. I used a 75/25 split, a 1D CNN student encoder and an 8-value latent, in simulation. My results therefore do not test the published method as it was designed.

</details>

## Results

### Main comparison

At 2× randomization, 30 episodes per test:

| | Baseline | RMA | CTS |
|---|---:|---:|---:|
| **Isaac Lab, with pushes** | | | |
| Survival | 73.3% | 23.3% | **86.7%** |
| Velocity error, lower is better | 0.239 m/s | 0.259 m/s | **0.157 m/s** |
| Forward distance | 0.42 m | 0.08 m | **1.85 m** |
| **MuJoCo, without pushes** | | | |
| Survival | **90.0%** | 100% (stands still) | 73.3% |
| Velocity error, lower is better | 0.351 m/s | 0.500 m/s | **0.327 m/s** |
| Forward distance | 3.20 m | 0.00 m | **4.19 m** |

The two simulators use different speed commands, so compare methods within a simulator, not between them. RMA is left out of the bold marks in MuJoCo because it does not walk. It barely moves in Isaac Lab either, so its survival never shows locomotion.

<details>
<summary><b>Full table: 1× and 2×, with and without pushes, and reward</b></summary>

Each cell shows 1× / 2× randomization.

| | Survival (%) | Velocity error (m/s) | Forward distance (m) | Reward |
|---|---:|---:|---:|---:|
| **Isaac Lab, with pushes** | | | | |
| Baseline | 100 / 73.3 | 0.144 / 0.239 | 1.46 / 0.42 | 2571 / 1800 |
| RMA | 80.0 / 23.3 | 0.201 / 0.259 | 0.04 / 0.08 | 1774 / 714 |
| CTS | **100 / 86.7** | **0.130 / 0.157** | **2.57 / 1.85** | **2630 / 2311** |
| **Isaac Lab, without pushes** | | | | |
| Baseline | **100 / 93.3** | 0.131 / **0.146** | 1.71 / **1.38** | 2604 / **2276** |
| RMA | 100 / 60.0 | 0.186 / 0.258 | 0.05 / 0.04 | 2202 / 935 |
| CTS | 100 / 86.7 | **0.110** / 0.156 | **2.68** / 1.16 | **2686** / 2202 |
| **MuJoCo, without pushes** | | | | |
| Baseline | **100 / 90.0** | 0.222 / 0.351 | 6.01 / 3.20 | **2350** / 1743 |
| RMA (stands still) | 100 / 100 | 0.500 / 0.500 | 0.01 / 0.00 | 2137 / 1827 |
| CTS | 100 / 73.3 | **0.177 / 0.327** | **8.21 / 4.19** | 1930 / 1109 |

</details>

### Why CTS earns less reward in MuJoCo

CTS travels further at 1× (8.21 ± 2.22 m against 6.01 ± 3.49 m), but its motion is rougher:

| MuJoCo, 1× / 2× | Baseline | CTS |
|---|---:|---:|
| Action smoothness (lower is better) | **0.48 / 0.73** | 1.36 / 2.21 |
| Foot slip (m/s, lower is better) | **1.26 / 1.42** | 1.97 / 1.98 |
| Joint torque variance (N²m², lower is better) | **9.7 / 12.4** | 18.2 / 21.9 |
| Gait adherence (higher is better) | **0.32 / 0.27** | 0.20 / 0.21 |

So the ranking depends on the metric: the baseline is safer and smoother, and CTS travels further.

### Ablation: what should the teacher see?

I also trained CTS with only part of the privileged information. The full set tracks the command best everywhere. In MuJoCo at 2× the smaller sets survive more often but succeed less often: surviving is not the same as following the command.

| 1× / 2× randomization | All 26 values | 16 dynamics values | 10 contact and torque values |
|---|---:|---:|---:|
| Isaac Lab, success (%) | **100 / 100** | 100 / 90 | 90 / 80 |
| Isaac Lab, velocity error (m/s) | **0.124 / 0.169** | 0.151 / 0.221 | 0.152 / 0.228 |
| MuJoCo, survival (%) | 100 / 77 | **100 / 90** | 100 / 87 |
| MuJoCo, success (%) | **97 / 53** | 60 / 43 | 53 / 33 |
| MuJoCo, velocity error (m/s) | **0.178 / 0.302** | 0.306 / 0.349 | 0.274 / 0.343 |

*Success means surviving with a velocity error under 0.3 m/s. This is a separate, earlier evaluation with 10 s episodes, so its numbers differ from the main table. Source: [`go2_cts_priv_ablation_table.md`](results/go2_cts_priv_ablation_table.md).*

### Why RMA is weak here

The evidence points to stage 2, the estimate of the latent:

- **The adaptation module hardly learned.** Its loss fell only from 0.98 to 0.94 ([figure](results/figures/fig_go2_rma_phase2_loss.png)). The target is scaled to unit variance, so always predicting the average would score about 1. The module recovered very little of the teacher's latent.
- **The teacher works and the student does not.** In an earlier Isaac Lab evaluation on rough ground with disturbances, the RMA teacher succeeded in 100% / 82% of episodes (1× / 2×) and the student in 64% / 38% ([table](results/go2_results_table.md)).

The teacher also fails in MuJoCo (0% / 3% success), so better estimation alone would not fix the transfer. This describes my implementation, not the published method.

### Learning curves

![Training reward of the three methods, and of CTS with less privileged information](docs/learning_curves.png)

All three training runs end at a similar reward, so none of the policies failed to train with PPO. The RMA curve covers only its teacher.

<details>
<summary><b>Details of the curves</b></summary>

Smoothed over 200 iterations, one run per curve. The final 100 iterations average 2106 for CTS, 2020 for the baseline and 1998 for the RMA teacher. Drops may come from the curriculum, which widens the velocity commands as the policy improves. Data: [`results/learning_curves/`](results/learning_curves).

The RMA curve comes from a run on May 18, 2026. The baseline and CTS runs are from May 10.

</details>

## Limits

- **Small samples:** CTS against the baseline at 2× is 26 against 22 of 30 episodes in Isaac Lab with pushes (p = 0.33), and 22 against 27 in MuJoCo (p = 0.18, Fisher's exact test).
- **One training run per method,** so differences between training seeds are not measured.
- **Simulation only,** and RMA and CTS are my versions, so this does not judge the published methods.
- **No log for part of the main table:** the Isaac Lab rows come from my course slides.
- **Open question:** I do not know why CTS lost its advantage in MuJoCo. Measuring how well the student recovers the teacher's latent there would show whether the estimator or the policy is at fault. I did not run that test.

<details>
<summary><b>Sources of the numbers, and statistics</b></summary>

- **Sources:** the main table is from my final course presentation (May 25, 2026). The MuJoCo rows are also in [`sim2sim_report_v2_matched.txt`](results/sim2sim_report_v2_matched.txt). The repository has no log for the Isaac Lab rows. Other files in `results/` and `logs/` come from other runs or test conditions.
- **Survival:** with 30 episodes, one episode is worth 3.3 points. CTS against the baseline at 2× is 26 against 22 episodes in Isaac Lab with pushes, and 22 against 27 in MuJoCo. Neither gap is statistically significant (Fisher's exact test, p = 0.33 and p = 0.18). RMA's drop at 2× with pushes is clear (7 of 30, p < 0.001 against the baseline).
- **Tracking in MuJoCo:** CTS's lower velocity error is within the noise (0.177 ± 0.062 against 0.222 ± 0.159 m/s at 1×, mean ± standard deviation). Its rougher actions and higher foot slip are clearly larger than the spread at 1×.
- **Training seeds:** each method has one trained policy here, so differences between seeds are not measured.

</details>

## Experiment details

<details>
<summary><b>Training, tests and speed commands</b></summary>

- **Training:** 25,000 PPO iterations per method, at 50 Hz control, with the same rewards and randomization. RMA then trains its adaptation module.
- **Tests:** 30 episodes per condition, no fine-tuning. "1×" is the training randomization and "2×" is twice as wide.
- **Commands differ between simulators.** MuJoCo commands a steady 0.5 m/s forward for 20 s. The Isaac Lab script draws random commands from the range used at the start of training (up to 0.3 m/s forward and 0.2 m/s sideways). Compare methods within a simulator, not distances or velocity errors between simulators.

</details>

<details>
<summary><b>What was randomized</b></summary>

| | Training range (1×) | Test range (2×) |
|---|---|---|
| Friction | 0.30 to 1.70 | 0.01 to 2.40 |
| Base mass | ×0.85 to 1.15 | ×0.70 to 1.30 |
| Base inertia | ×0.70 to 1.30 | ×0.40 to 1.60 |
| Center of mass offset | ±0.08 m | ±0.16 m |
| Motor stiffness (Kp) | ×0.70 to 1.30 | ×0.40 to 1.60 |
| Motor damping (Kd) | ×0.65 to 1.35 | ×0.30 to 1.70 |
| Action delay | 0 to 30 ms | 0 to 45 ms |

</details>

<details>
<summary><b>How each metric is defined</b></summary>

| Metric | Definition |
|---|---|
| Survival | Share of episodes that reach the time limit without a fall |
| Velocity error | Length of the difference between commanded and actual horizontal velocity, averaged over the episode |
| Forward distance | Distance covered in the commanded direction |
| Reward | Sum of the training reward over the episode |
| Action smoothness | Squared second difference of the actions, ‖aₜ − 2aₜ₋₁ + aₜ₋₂‖². Lower is smoother |
| Foot slip | Foot speed at the moment of touchdown |
| Gait adherence | 1 for a perfect trot, near 0 for none |

</details>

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

## References

1. A. Kumar, Z. Fu, D. Pathak, J. Malik. [RMA: Rapid Motor Adaptation for Legged Robots](https://arxiv.org/abs/2107.04034). RSS 2021.
2. H. Wang, H. Luo, W. Zhang, H. Chen. [CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion](https://arxiv.org/abs/2405.10830). arXiv 2024.
3. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). arXiv 2017.
4. J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, P. Abbeel. [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907). arXiv 2017.
5. M. Mittal et al. [Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning](https://arxiv.org/abs/2511.04831). arXiv 2025. The training simulator framework.

**Software:** [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

## License

BSD 3-Clause, see [LICENSE](LICENSE).
