"""Checks the Python environment against values recorded from the TypeScript runtime.
Run: python parity_test.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "envs"))
from live_webrtc_env import LiveWebRTCEnv  # noqa: E402


def main():
    with open(os.path.join(HERE, "parity_fixture.json")) as f:
        cases = json.load(f)
    for case in cases:
        env = LiveWebRTCEnv(viewers=case["viewers"])
        obs, _ = env.reset(seed=0, options={k: case[k] for k in ("conditions", "trace", "mode")})
        for step, action in enumerate(case["actions"]):
            np.testing.assert_allclose(obs, case["observations"][step], atol=1e-6, err_msg=f"observation {step}")
            obs, reward, terminated, truncated, _ = env.step(action)
            np.testing.assert_allclose(reward, case["rewards"][step], atol=1e-9, err_msg=f"reward {step}")
            assert not terminated and truncated == (step == len(case["actions"]) - 1)
    print(f"Parity holds for {len(cases)} cases.")


if __name__ == "__main__":
    main()
