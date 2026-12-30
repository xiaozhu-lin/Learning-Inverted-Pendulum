import argparse
import json
from datetime import datetime
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.utils import check_for_correct_spaces

from environment import ENV_NAMES


ALGORITHMS = {'PPO': PPO, 'SAC': SAC}
LOG_DIR = Path(__file__).resolve().parent / 'tensorboard'


def load_model(path, algorithm, env):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    model = ALGORITHMS[algorithm].load(path, device='cpu')
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
    except ValueError as error:
        raise ValueError(f'{path} does not match {env.spec.id}. Check the observation and force ranges.') from error
    return model


def train(task='swing-up', algorithm='PPO', total_timesteps=1500000, seed=37,
          checkpoint=None, log_dir=LOG_DIR):
    if total_timesteps <= 0:
        raise ValueError('Training steps must be positive.')

    with gym.make(ENV_NAMES[task]) as env:
        if checkpoint is None:
            model = ALGORITHMS[algorithm]('MlpPolicy', env, seed=seed, device='cpu', verbose=1)
        else:
            # Continue from the saved policy and optimizer. SAC starts with an empty replay buffer.
            model = load_model(checkpoint, algorithm, env)
            model.set_env(env)
            model.set_random_seed(seed)

        run_dir = Path(log_dir) / task / algorithm / 'sb3' / datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
        run_dir.mkdir(parents=True)
        print(f'Training directory | {run_dir}', flush=True)
        settings = {
            'task': task, 'algorithm': algorithm, 'seed': seed, 'total_timesteps': total_timesteps,
            'checkpoint': str(Path(checkpoint).resolve()) if checkpoint else None,
        }
        (run_dir / 'settings.json').write_text(json.dumps(settings, indent=4))
        model.tensorboard_log = str(run_dir)
        try:
            model.learn(total_timesteps=total_timesteps, reset_num_timesteps=checkpoint is None)
        except KeyboardInterrupt:
            model.save(run_dir / 'stopped.zip')
            raise

        path = run_dir / 'chkpt.zip'
        model.save(path)
        print(f'Saved | {path}')
        return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a Stable Baselines3 pendulum policy.')
    parser.add_argument('--task', choices=ENV_NAMES, default='swing-up')
    parser.add_argument('--algorithm', choices=ALGORITHMS, default='PPO')
    parser.add_argument('--steps', type=int, default=1500000)
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--checkpoint', type=Path, help='Continue training from a compatible policy.')
    args = parser.parse_args()

    train(args.task, args.algorithm, args.steps, args.seed, args.checkpoint)
