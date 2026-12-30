from typing import Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from inverted_pendulum import InvertedPendulumSimulator, mapping_period


ENV_NAMES = {
    'balance': 'InvertedPendulumBalance-v0',
    'swing-up': 'InvertedPendulumSwingUp-v0',
}


class InvertedPendulumBalanceEnv(gym.Env):
    """Balance near the upright equilibrium. Angles are in radians."""

    metadata = {'render_modes': ['log'], 'render_fps': 50}
    is_swingup = False

    def __init__(self, render_mode:Optional[str]=None):
        if render_mode not in (None, 'log'):
            raise ValueError("Use simulation.ipynb for video rendering.")
        self.render_mode = render_mode
        self.control_dt = 0.02  # [s]
        self.sim = InvertedPendulumSimulator(cart_mass=1.0, pole_mass=0.1, pole_length=1.0,
                                              cart_friction=0.0, pole_friction=0.0)
        self.control_steps = round(self.control_dt / self.sim.dt)
        if not np.isclose(self.control_steps * self.sim.dt, self.control_dt):
            raise ValueError('Control interval must be a multiple of the simulation step.')

        # Keep the observation dtype and force range of the original SB3 checkpoints.
        state_dim = 5 if self.is_swingup else 4
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(state_dim,), dtype=np.float64)
        self.action_space = spaces.Box(-10.0, 10.0, shape=(1,), dtype=np.float32)

    @property
    def time(self):
        return self.sim.time

    def _get_observation(self):
        sim = self.sim
        if self.is_swingup:
            return np.array([sim.cart_position, sim.cart_velocity, np.sin(sim.pole_angle),
                             np.cos(sim.pole_angle), sim.pole_angular_velocity], dtype=np.float64)
        return np.array([sim.cart_position, sim.cart_velocity, sim.pole_angle,
                         sim.pole_angular_velocity], dtype=np.float64)

    def reset(self, *, seed:Optional[int]=None, options:Optional[dict]=None):
        super().reset(seed=seed)
        angle = np.pi if self.is_swingup else 0.5
        state = {
            'cart_position': self.np_random.uniform(-0.5, 0.5),
            'cart_velocity': self.np_random.uniform(-0.5, 0.5),
            'pole_angle': self.np_random.uniform(-angle, angle),
            'pole_angular_velocity': self.np_random.uniform(-0.5, 0.5),
        }
        if options:
            for key in state:
                if key in options:
                    state[key] = float(options[key])
        if not np.isfinite(list(state.values())).all():
            raise ValueError('Initial state must be finite.')

        self.sim.reset(**state)
        return self._get_observation(), {}

    def step(self, action:np.ndarray):
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError('Expected one force in [-10, 10] N.')

        sim = self.sim
        reason = None
        for _ in range(self.control_steps):
            sim.step(action)
            if abs(sim.cart_position) >= 3.0:
                reason = 'cart limit'
                break
            if not self.is_swingup and abs(sim.pole_angle) >= np.pi / 2:
                reason = 'pole limit'
                break

        observation = self._get_observation()
        if not np.isfinite(observation).all():
            raise FloatingPointError('Non-finite pendulum state.')

        theta = mapping_period(sim.pole_angle, [-np.pi, np.pi])
        cost = (1.0 * sim.cart_position ** 2 +
                0.1 * sim.cart_velocity ** 2 +
                1.0 * theta ** 2 +
                0.1 * sim.pole_angular_velocity ** 2 +
                0.05 * action[0] ** 2)

        # Gymnasium's TimeLimit wrapper handles the 500-step horizon.
        return observation, float(1.0 / (1.0 + cost)), reason is not None, False, {'reason': reason}

    def render(self):
        if self.render_mode == 'log':
            return {'timestamp': self.time}


class InvertedPendulumSwingUpEnv(InvertedPendulumBalanceEnv):
    """Start over the full angular range and observe sin(theta), cos(theta)."""

    is_swingup = True


for task, env_class in [('balance', InvertedPendulumBalanceEnv), ('swing-up', InvertedPendulumSwingUpEnv)]:
    gym.register(id=ENV_NAMES[task], entry_point=env_class, max_episode_steps=500)


if __name__ == '__main__':
    for env_name in ENV_NAMES.values():
        with gym.make(env_name) as env:
            observation, info = env.reset(seed=37)
            env.action_space.seed(37)
            total_reward = 0.0
            for step in range(1, env.spec.max_episode_steps + 1):
                observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
                total_reward += reward
                if terminated or truncated:
                    break
            print(f"{env_name} | {step} steps | reward {total_reward:.3f} | {info['reason'] or 'time limit'}")
