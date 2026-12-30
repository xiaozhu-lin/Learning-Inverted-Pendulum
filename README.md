# Learning-Inverted-Pendulum

## Introduction

This project compares classical and reinforcement learning controllers for cart–pole swing-up and balance. Run [simulation.ipynb](simulation.ipynb) to compare trajectories.

## Inverted Pendulum Dynamics

The [simulator](inverted_pendulum.py) integrates the cart–pole dynamics at 1 ms intervals. Controllers update the horizontal force every 20 ms. The pole angle is zero when upright.

[动力学建模-拉格朗日方程](https://zhuanlan.zhihu.com/p/358140662)

[Equations of Motion for the Inverted Pendulum (2DOF) Using Lagrange's Equations](https://www.youtube.com/watch?v=Fo7kuUAHj3s&t=761s)

[简单倒立摆建模](https://blog.csdn.net/qq_39721119/article/details/106861805)

[Correct equations for the dynamics of the cart-pole system](https://coneural.org/florian/papers/05_cart_pole.pdf)

## Results

**Training for swing-up.** A key step in training this PPO policy was to represent the pole angle continuously over the full 360° range. The [swing-up environment](environment.py) encodes one angle as two inputs, $(\sin\theta, \cos\theta)$. When the pole moves from +179° to −179°, the physical rotation is only 2°, but the wrapped angle jumps by 358°. The two inputs change smoothly across this boundary, so the policy sees nearby orientations as nearby observations.

**Swing-up comparison.** Both controllers started from rest at a cart position of 0.083 m and a pole angle of 162.7° (seed 732). Both brought the pole upright during the 10 s trial.

| Controller | Peak absolute cart position | Maximum absolute pole angle in the final second |
| --- | ---: | ---: |
| Energy injection + LQR | 0.977 m | 0.037° |
| Full Spectrum PPO | 0.780 m | 0.452° |

**Smoother transition to balance.** In this trial, the PPO policy swung the pole upright without the pronounced force jump seen when the other controller switched from energy injection to LQR. At that switch (3.86–3.88 s), the commanded force changed from −0.31 N to −5.01 N in one 20 ms interval. The largest absolute change over any 20 ms interval was **4.69 N for energy injection + LQR** and **1.42 N for PPO**.

PPO also limited the maximum cart displacement to 0.780 m, while energy injection + LQR held the pole closer to upright in the final second.

![Cart position, velocity, pole angle, angular velocity and control force](outputs/2026-12-30_inverted-pendulum_a/inverted-pendulum_2026-12-30_a_overview.png)

![Swing-up comparison between energy injection with LQR and Full Spectrum PPO](outputs/2026-12-30_inverted-pendulum_a/inverted-pendulum_2026-12-30_a.gif)

[Video](outputs/2026-12-30_inverted-pendulum_a/inverted-pendulum_2026-12-30_a.mp4) · [Trajectory data](outputs/2026-12-30_inverted-pendulum_a/inverted-pendulum_2026-12-30_a.pkl)

**PPO evaluation.** In a separate [deterministic evaluation](evaluation.py) with seeds 37–46, the [swing-up policy](tensorboard/swing-up/PPO/sb3/chkpt.zip) completed all 10 episodes without reaching the cart limit. Mean return was 343.97 (SD 41.12). The largest absolute pole angle at 10 s was 0.22°.

## Logs

### 2026-12-30

1. Archived the original [r-gym code](archive/) and separated the pendulum simulator from the [Gymnasium environments](environment.py).
2. Reorganized [simulation.ipynb](simulation.ipynb) around a shared initial state and added trajectory, figure and video exports.
3. Updated [training.py](training.py) for PPO and SAC, added [evaluation.py](evaluation.py), and tested both algorithms on balance and swing-up.
4. Grouped logs and policies under [tensorboard/](tensorboard/) and removed the MAgIC-RL dependency and its checkpoints.
