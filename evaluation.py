import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np

from environment import ENV_NAMES
from training import ALGORITHMS, LOG_DIR, load_model


def latest_checkpoint(task, algorithm, log_dir=LOG_DIR):
    folder = Path(log_dir) / task / algorithm / 'sb3'
    runs = sorted(folder.glob('????-??-??_??-??-??_??????/chkpt.zip'))
    if runs:
        return runs[-1]
    if (folder / 'chkpt.zip').is_file():
        return folder / 'chkpt.zip'
    raise FileNotFoundError(f'No completed {task} {algorithm} run in {folder}. Supply --checkpoint or train first.')


def evaluate(task='swing-up', algorithm='PPO', checkpoint=None, episodes=10, seed=37):
    if episodes <= 0:
        raise ValueError('Episode count must be positive.')

    path = checkpoint or latest_checkpoint(task, algorithm)
    print(f'Evaluation | {path}')
    results = []
    with gym.make(ENV_NAMES[task]) as env:
        model = load_model(path, algorithm, env)
        for episode in range(episodes):
            observation, info = env.reset(seed=seed + episode)
            total_reward = 0.0
            for step in range(1, env.spec.max_episode_steps + 1):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if terminated or truncated:
                    break

            sim = env.unwrapped.sim
            result = {
                'seed': seed + episode, 'reward': total_reward, 'steps': step,
                'duration': sim.time, 'reason': info['reason'] or 'time limit',
                'cart_position': sim.cart_position, 'pole_angle_deg': np.rad2deg(sim.pole_angle),
            }
            results.append(result)
            print(f"Seed {result['seed']} | reward {total_reward:.2f} | {step} steps | "
                  f"x {sim.cart_position:.3f} m | angle {result['pole_angle_deg']:.2f} deg | {result['reason']}")

    rewards = [result['reward'] for result in results]
    print(f'Return mean {np.mean(rewards):.2f} | std {np.std(rewards):.2f}')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a Stable Baselines3 pendulum policy.')
    parser.add_argument('--task', choices=ENV_NAMES, default='swing-up')
    parser.add_argument('--algorithm', choices=ALGORITHMS, default='PPO')
    parser.add_argument('--checkpoint', type=Path, help='Default to the latest completed run.')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seed', type=int, default=37)
    args = parser.parse_args()

    evaluate(args.task, args.algorithm, args.checkpoint, args.episodes, args.seed)
