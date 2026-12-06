"""Trains one DQN (or Double DQN) model per room size (1 and 2 viewers) on the same environment as
PPO. Two viewers share one Discrete(25) action, index a * 5 + b, as in encodeAction (lib/qlearning.ts).
No action is masked in training; the browser masks levels the source cannot deliver. With --caps, half the
episodes limit the source and the environment clamps higher requests."""
import argparse
import os
import sys
import time

import gymnasium as gym
import torch
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "envs"))
from live_webrtc_env import N_LEVELS, LiveWebRTCEnv  # noqa: E402

PREFIX = {"dqn": "model_dqn", "ddqn": "model_ddqn"}
# The selected settings and the seed of the shipped model. See REPORT.md for how they were chosen.
BASE = dict(learning_rate=3e-4, buffer_size=200_000, batch_size=128, gamma=0.9, target_update_interval=10_000,
            train_freq=1, gradient_steps=1)
DEFAULTS = {"dqn": BASE, "ddqn": {**BASE, "gamma": 0.8}}
SEEDS = {"dqn": 1, "ddqn": 11}


class JointAction(gym.ActionWrapper):
    """Presents two viewers' levels as a single discrete action."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = spaces.Discrete(N_LEVELS * N_LEVELS)

    def action(self, action):
        return list(divmod(int(action), N_LEVELS))


class DoubleDQN(DQN):
    """The online network picks the next action and the target network values it."""

    def compute_targets(self, data):
        discounts = data.discounts if data.discounts is not None else self.gamma
        with torch.no_grad():
            best = self.q_net(data.next_observations).argmax(dim=1, keepdim=True)
            next_q = self.q_net_target(data.next_observations).gather(1, best)
            # data.dones is 0 for runs cut off by the time limit, so their final value is still bootstrapped.
            return data.rewards + (1 - data.dones) * discounts * next_q

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        """DQN.train from stable-baselines3 2.9 with only the target changed."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            target = self.compute_targets(data)
            current = torch.gather(self.q_net(data.observations), dim=1, index=data.actions.long())
            loss = F.smooth_l1_loss(current, target)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", sum(losses) / len(losses))


ALGORITHMS = {"dqn": DQN, "ddqn": DoubleDQN}


def make_env(viewers, caps=False):
    def _init():
        env = LiveWebRTCEnv(viewers=viewers, caps=caps)
        return JointAction(env) if viewers == 2 else env
    return _init


def train_for_viewers(args, viewers: int, params: dict):
    env = DummyVecEnv([make_env(viewers, args.caps) for _ in range(args.envs)])
    # The model seed also seeds the environments (seed, seed + 1, ...), so keep seeds at least
    # --envs apart to avoid two runs sharing training traces.
    model = ALGORITHMS[args.algo](
        "MlpPolicy", env, learning_starts=10_000, exploration_fraction=0.3, exploration_final_eps=0.05,
        policy_kwargs=dict(net_arch=[128, 128]), seed=args.seed, device="cpu", verbose=0, **params,
    )
    print(f"Training {args.algo} for viewers={viewers}, {args.timesteps} timesteps, seed={args.seed}, {params}", flush=True)
    started = time.time()
    model.learn(total_timesteps=args.timesteps)
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"{PREFIX[args.algo]}_v{viewers}.zip")
    model.save(out)
    print(f"Saved {out} after {time.time() - started:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=list(ALGORITHMS), nargs="+", default=list(ALGORITHMS))
    parser.add_argument("--viewers", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    parser.add_argument("--timesteps", type=int, default=1_500_000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--caps", action="store_true", help="train with randomly capped source levels")
    parser.add_argument("--seed", type=int, default=None, help="defaults to the shipped model's seed")
    parser.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    for name, value in BASE.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for algo in args.algo:
        params = {name: getattr(args, name) if getattr(args, name) is not None else value
                  for name, value in DEFAULTS[algo].items()}
        for viewers in args.viewers:
            seed = SEEDS[algo] if args.seed is None else args.seed
            train_for_viewers(argparse.Namespace(**{**vars(args), "algo": algo, "seed": seed}), viewers, params)


if __name__ == "__main__":
    main()
