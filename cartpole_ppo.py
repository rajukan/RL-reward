"""Train PPO to balance a pole, comparing it before and after training.

python cartpole_ppo.py            train and print scores
python cartpole_ppo.py --watch    also open a window showing the trained agent
"""

import argparse
import os
import subprocess
import sys

if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:  # running on Kaggle
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "stable-baselines3==2.9.2"])

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

ENV_ID = "CartPole-v1"  # +1 reward per step the pole stays up, max 500


def score(model, env, deterministic=True):
    mean, std = evaluate_policy(model, env, n_eval_episodes=10, deterministic=deterministic)
    return f"{mean:.0f} +/- {std:.0f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()

    eval_env = Monitor(gym.make(ENV_ID))
    model = PPO("MlpPolicy", ENV_ID, seed=0, device="cpu", tensorboard_log="runs")

    # Untrained: sample actions, which is close to random play.
    print("Reward before training:", score(model, eval_env, deterministic=False))
    model.learn(total_timesteps=args.steps)
    print("Reward after training: ", score(model, eval_env))
    eval_env.close()

    model.save("models/cartpole_ppo")

    if args.watch:
        env = gym.make(ENV_ID, render_mode="human")
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        env.close()


if __name__ == "__main__":
    main()
