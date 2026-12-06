"""Trains one MaskablePPO model per room size (1 and 2 viewers). Reward mode
is randomized per episode (see LiveWebRTCEnv.reset), and the mode one-hot in
the observation is how the single model learns to serve all three objectives."""
import argparse
import os
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

import sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "envs"))
from live_webrtc_env import LiveWebRTCEnv  # noqa: E402

def mask_fn(env):
    return env.action_masks()

def make_env(viewers, seed, caps=False):
    def _init():
        env = LiveWebRTCEnv(viewers=viewers, seed=seed, caps=caps)
        return ActionMasker(env, mask_fn)
    return _init

def train_for_viewers(viewers: int, total_timesteps: int, n_envs: int, gamma: float, out_dir: str, seed: int, caps: bool = False):
    VecCls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    env = VecCls([make_env(viewers, seed=seed * 1000 + s, caps=caps) for s in range(n_envs)])
    model = MaskablePPO(
        "MlpPolicy", env, learning_rate=3e-4, n_steps=256, batch_size=256, n_epochs=10,
        gamma=gamma, gae_lambda=0.95, ent_coef=0.01, policy_kwargs=dict(net_arch=[128, 128]), verbose=1,
        seed=seed, device="cpu",
    )
    print(f"Training PPO for viewers={viewers}, {total_timesteps} timesteps, {n_envs} envs, gamma={gamma}...")
    model.learn(total_timesteps=total_timesteps)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"model_v{viewers}.zip")
    model.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewers", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    parser.add_argument("--timesteps", type=int, default=1_500_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--caps", action="store_true", help="train with randomly capped source levels")
    parser.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    for v in args.viewers:
        train_for_viewers(v, args.timesteps, args.envs, args.gamma, args.out, args.seed, args.caps)
