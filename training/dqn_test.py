"""Checks the DQN additions: the joint action encoding and the Double DQN target.
Run: python dqn_test.py"""
from types import SimpleNamespace

import numpy as np
import torch

from train_dqn import DoubleDQN, JointAction, make_env


def main():
    env = make_env(2)()
    assert isinstance(env, JointAction) and env.action_space.n == 25
    env.reset(seed=0)
    assert env.step(3 * 5 + 1)[4]["levels"] == [3, 1]  # encodeAction in lib/qlearning.ts
    assert make_env(1)().action_space.n == 5

    # The online network prefers action 1; the target network values it at 2, although its own maximum is 7.
    model = SimpleNamespace(gamma=0.5, q_net=lambda o: torch.tensor([[0.0, 9.0]] * len(o)),
                            q_net_target=lambda o: torch.tensor([[7.0, 2.0]] * len(o)))
    data = SimpleNamespace(next_observations=torch.zeros(2, 1), rewards=torch.ones(2, 1),
                           dones=torch.tensor([[0.0], [1.0]]), discounts=None)
    assert DoubleDQN.compute_targets(model, data).tolist() == [[2.0], [1.0]]

    # A run that ends on the time limit is stored as not done, so its final value is bootstrapped.
    learner = DoubleDQN("MlpPolicy", make_env(1)(), buffer_size=1000, learning_starts=1000, device="cpu")
    learner.learn(total_timesteps=201)
    stored = learner.replay_buffer
    assert stored.dones[199, 0] == 1 and stored.timeouts[199, 0] == 1
    assert stored._get_samples(np.array([199])).dones.item() == 0
    print("DQN checks pass.")


if __name__ == "__main__":
    main()
