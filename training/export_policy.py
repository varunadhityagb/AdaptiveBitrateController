"""Extracts trained networks into the JSON shape lib/policy/mlp.ts expects: alternating {W, b} layers
with a linear last layer. PPO uses tanh between hidden layers (SB3's MlpExtractor + action_net) and
DQN uses ReLU (q_net). There is no VecNormalize, since build_obs already normalizes everything, so
there is no running mean/std to export.

python export_policy.py                     # PPO: policy_v1.json, policy_v2.json
python export_policy.py --algo dqn ddqn     # dqn_v*.json, ddqn_v*.json and dqn_parity_fixture.json
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import torch
import torch.nn as nn
from sb3_contrib import MaskablePPO
from stable_baselines3 import DQN

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "envs"))

SPEC_PATH = os.path.join(HERE, "..", "shared", "obs-spec.json")
PARITY_PATH = os.path.join(HERE, "parity_fixture.json")
NAMES = {"ppo": "PPO", "dqn": "DQN", "ddqn": "Double DQN"}


def linear_layers(modules):
    return [{"W": m.weight.detach().cpu().numpy().tolist(), "b": m.bias.detach().cpu().numpy().tolist()}
            for m in modules if isinstance(m, nn.Linear)]


def extract_ppo(model):
    return linear_layers([*model.policy.mlp_extractor.policy_net, model.policy.action_net])


def extract_dqn(model):
    return linear_layers(model.policy.q_net.q_net)


def export(algo: str, viewers: int, model_dir: str, out_dir: str):
    stem = "model" if algo == "ppo" else f"model_{algo}"
    loader = MaskablePPO if algo == "ppo" else DQN
    model = loader.load(os.path.join(model_dir, f"{stem}_v{viewers}.zip"), device="cpu",
                        **({} if algo == "ppo" else {"buffer_size": 1}))
    with open(SPEC_PATH) as f:
        obs_spec = json.load(f)

    kind = {"kind": "mlp"} if algo == "ppo" else {
        "kind": "dqn", "algorithm": "dqn" if algo == "dqn" else "double-dqn", "activation": "relu"}
    artifact = {
        "schemaVersion": 3,
        **kind,
        "id": f"{algo}-v{viewers}-{int(datetime.now(timezone.utc).timestamp())}",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "profile": {"name": f"{NAMES[algo]} ({viewers} viewer{'s' if viewers > 1 else ''})",
                    "rewardModes": obs_spec["rewardModes"], "viewers": [viewers]},
        "obsSpec": obs_spec,
        "layers": extract_ppo(model) if algo == "ppo" else extract_dqn(model),
        "evaluation": {"averageReward": 0.0, "averageLevel": 0.0, "freezeRate": 0.0, "switchRate": 0.0, "underutilization": 0.0},
    }
    os.makedirs(out_dir, exist_ok=True)
    name = f"{'policy' if algo == 'ppo' else algo}_v{viewers}.json"
    out_path = os.path.join(out_dir, name)
    with open(out_path, "w") as f:
        json.dump(artifact, f)
    if algo != "ppo":
        record_q_values(model, viewers, name, out_dir)
    print(f"Wrote {out_path}. Fill in its evaluation with: npm run compare -- --embed")


def record_q_values(model, viewers: int, name: str, out_dir: str):
    """Saves PyTorch's Q-values on recorded observations, so the TypeScript forward pass can be checked."""
    with open(PARITY_PATH) as f:
        observations = [o for case in json.load(f) if case["viewers"] == viewers for o in case["observations"]]
    with torch.no_grad():
        values = model.policy.q_net(torch.tensor(observations, dtype=torch.float32)).tolist()
    path = os.path.join(out_dir, "dqn_parity_fixture.json")
    saved = {}
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
    saved[name] = {"observations": observations, "qValues": values}
    with open(path, "w") as f:
        json.dump(saved, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", default=HERE, help="where the model zips are; JSON is written there too")
    parser.add_argument("--algo", nargs="+", choices=list(NAMES), default=["ppo"])
    args = parser.parse_args()
    for algo in args.algo:
        for v in (1, 2):
            export(algo, v, args.directory, args.directory)
