"""Live P2P adaptation environment. Each step is one two-second Flux decision cycle: the agent sees
what the browser measured over the previous interval, sets a level per viewer, and is rewarded for
what the next interval delivers. The simulation lives in ../network_sim.py; observation order follows
shared/obs-spec.json and the reward follows rewardFor in lib/qlearning.ts."""
import json
import os
import sys

import numpy as np
import gymnasium as gym
from gymnasium import spaces

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from network_sim import BITRATES, STEP_SEC, clamp, play_interval, training_episode, update_estimates  # noqa: E402

SPEC_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "shared", "obs-spec.json")
with open(SPEC_PATH) as f:
    OBS_SPEC = json.load(f)

N_LEVELS = len(BITRATES)
REWARD_WEIGHTS = {  # lib/levels.ts
    "balanced": {"quality": 1.45, "freeze": 3.5, "switching": 0.35, "underuse": 0.65},
    "quality": {"quality": 1.9, "freeze": 2.8, "switching": 0.2, "underuse": 0.85},
    "stall-avoidant": {"quality": 1.1, "freeze": 4.75, "switching": 0.4, "underuse": 0.35},
}
MODES = OBS_SPEC["rewardModes"]
N = OBS_SPEC["normalization"]
NEUTRAL = OBS_SPEC["neutralSlot"]
HISTORY = OBS_SPEC["historyLen"]
EPISODE_STEPS = 200
FREEZE_FLAG = 0.25  # buildObsInput in lib/policy/inputs.ts


def reward_for(levels, previous, capacity, impairment, mode):
    w = REWARD_WEIGHTS[mode]
    requested = sum(BITRATES[l] for l in levels)
    quality = sum(l / (N_LEVELS - 1) for l in levels) / len(levels)
    switches = sum(abs(l - p) / 4 for l, p in zip(levels, previous)) / len(levels)
    underuse = max(0.0, capacity - requested) / max(capacity, 1.0)
    overload_ratio = max(0.0, requested - capacity) / max(capacity, 1.0)
    overload = min(1.0, max(0.0, overload_ratio - 0.05) / 0.45)
    penalty = w["freeze"] * max(clamp(impairment, 0.0, 1.0), overload)
    return w["quality"] * quality - penalty - w["switching"] * switches - w["underuse"] * underuse


class LiveWebRTCEnv(gym.Env):
    """viewers is fixed per instance; train.py trains one model per room size."""

    def __init__(self, viewers: int = 2, seed=None, fixed_mode: str | None = None, caps: bool = False):
        super().__init__()
        assert viewers in (1, 2)
        self.viewers = viewers
        self.fixed_mode = fixed_mode
        # caps=True: half the episodes limit the source to levels 0..k (k drawn from 0-3), as supportedLevelIds
        # does for a camera below 1080p. Requests above k are clamped like capLevels in lib/policy/inputs.ts.
        self.caps = caps
        self.max_level = N_LEVELS - 1
        self.action_space = spaces.MultiDiscrete([N_LEVELS] * viewers) if viewers == 2 else spaces.Discrete(N_LEVELS)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(len(OBS_SPEC["features"]),), dtype=np.float32)
        self._initial_seed = seed

    def reset(self, seed=None, options=None):
        if seed is None:
            seed, self._initial_seed = self._initial_seed, None
        super().reset(seed=seed)
        options = options or {}
        if "trace" in options:  # used by the parity test
            self.conditions, self.trace = options["conditions"], options["trace"]
        else:
            self.conditions, self.trace = training_episode(self.np_random, self.viewers, EPISODE_STEPS + 1)
        self.max_level = options.get("max_level", N_LEVELS - 1)
        if self.caps and "max_level" not in options and self.np_random.random() < 0.5:
            self.max_level = int(self.np_random.integers(0, N_LEVELS - 1))
        self.mode = options.get("mode") or self.fixed_mode or str(self.np_random.choice(MODES))
        self.t = 0
        self.levels = [0] * self.viewers  # the host page also starts every viewer at Economy
        self.last_switch = [0] * self.viewers
        self.delivery_hist = [[] for _ in range(self.viewers)]
        self.rtt_hist = [[] for _ in range(self.viewers)]
        self.estimates = update_estimates(None, self.trace[0])
        self.played = play_interval(self.levels, self.trace[0], self.estimates, self.conditions)
        self._observe_interval()
        return self._obs(), {}

    def action_masks(self):
        # Every level is legal unless the episode's source is capped.
        return np.tile(np.arange(N_LEVELS) <= self.max_level, self.viewers)

    def _observe_interval(self):
        for i, v in enumerate(self.played["viewers"]):
            self.delivery_hist[i] = (self.delivery_hist[i] + [v["delivery"]])[-HISTORY:]
            self.rtt_hist[i] = (self.rtt_hist[i] + [v["rtt"]])[-HISTORY:]

    def _obs(self):
        seen = self.played["viewers"]
        age = [(self.t + 1 - at) * STEP_SEC for at in self.last_switch]

        def slots(value, neutral):
            return [value(i) if i < self.viewers else NEUTRAL[neutral] for i in range(2)]

        out = [self.viewers / OBS_SPEC["maxViewers"]]
        out += [clamp(x / N["headroomScale"], 0, 2) for x in slots(lambda i: seen[i]["estimate"] / BITRATES[self.levels[i]], "headroom")]
        out += [clamp(x, 0, 2) for x in slots(lambda i: seen[i]["delivery"], "delivery")]
        out += [clamp(x / N["rttMsScale"], 0, 2) for x in slots(lambda i: seen[i]["rtt"], "rtt")]
        out += [clamp(x, 0, 1) for x in slots(lambda i: seen[i]["loss"], "loss")]
        out += [clamp(x / N["jitterSecScale"], 0, 2) for x in slots(lambda i: seen[i]["jitter"], "jitter")]
        out += slots(lambda i: 1.0 if seen[i]["impairment"] >= FREEZE_FLAG else 0.0, "freeze")
        out += [x / N["levelMax"] for x in slots(lambda i: self.levels[i], "level")]
        out += [clamp(x / N["switchAgeSecScale"], 0, 1) for x in slots(lambda i: age[i], "switchAge")]
        aggregate = sum(v["estimate"] for v in seen) / sum(BITRATES[l] for l in self.levels)
        out.append(clamp(aggregate / N["aggregateHeadroomScale"], 0, 2))
        for histories, neutral, scale in ((self.delivery_hist, "delivery", 1.0), (self.rtt_hist, "rtt", N["rttMsScale"])):
            for i in range(2):
                hist = histories[i] if i < self.viewers else []
                hist = [NEUTRAL[neutral]] * (HISTORY - len(hist)) + hist
                out += [clamp(v / scale, 0, 2) for v in hist]
        out += [1.0 if self.mode == m else 0.0 for m in MODES]
        return np.array(out, dtype=np.float32)

    def step(self, action):
        levels = [min(int(a), self.max_level) for a in np.atleast_1d(action)]
        previous = self.levels
        self.t += 1
        sample = self.trace[self.t]
        self.estimates = update_estimates(self.estimates, sample)
        self.played = play_interval(levels, sample, self.estimates, self.conditions)
        reward = reward_for(levels, previous, self.played["capacity"], self.played["impairment"], self.mode)
        for i, level in enumerate(levels):
            if level != previous[i]:
                self.last_switch[i] = self.t
        self.levels = levels
        self._observe_interval()
        # The run ends on a time limit, so it is truncated: PPO still bootstraps the final value.
        truncated = self.t >= len(self.trace) - 1
        info = {"impairment": self.played["impairment"], "levels": levels}
        return self._obs(), reward, False, truncated, info
