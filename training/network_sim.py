"""Training network conditions and the two-second adaptation cycle. This is a port of
lib/compare/trace.ts (training distribution) and lib/compare/sim.ts; training/parity_test.py checks that
the simulation, observation and reward match the TypeScript ones."""
import numpy as np

BITRATES = [250_000, 600_000, 1_200_000, 2_500_000, 4_500_000]  # QUALITY_LEVELS videoBitrate, lib/levels.ts
STEP_SEC = 2.0
RAMP_UP = 0.12
BACK_OFF = 0.55
INITIAL_ESTIMATE = 1_000_000
DROP_PROB = 0.04
SPIKE_PROB = 0.03
# DEFAULT_PROFILE in lib/qlearning.ts
TRAINING_RANGE = {"min": 200_000, "max": 20_000_000, "volatility": 0.2, "latency": 55.0, "loss": 0.006}


def clamp(x, lo, hi):
    return min(hi, max(lo, x))


def _link(rng, r):
    base, left = 0.0, 0.0

    def sample():
        nonlocal base, left
        left -= STEP_SEC
        if left <= 0:
            base = r["min"] * (r["max"] / r["min"]) ** rng.random()
            left = 4 + rng.random() * 16
        value = base * (1 + rng.standard_normal() * r["volatility"])
        u = rng.random()
        if u < DROP_PROB:
            value *= 0.05 + rng.random() * 0.25
        elif u < DROP_PROB + SPIKE_PROB:
            value *= 1.5 + rng.random() * 0.7
        return float(max(50_000, value))

    return sample


def training_episode(rng: np.random.Generator, viewers: int, steps: int, r=TRAINING_RANGE):
    """Returns (conditions, trace) in the same shape as the TypeScript LinkSample."""
    conditions = {"rttMs": r["latency"] * (0.4 + rng.random() * 1.8), "loss": r["loss"] * rng.random() * 2}
    uplink = _link(rng, r)
    downlinks = [_link(rng, r) for _ in range(viewers)]

    def noise(scale):
        return [float(rng.standard_normal() * scale) for _ in range(viewers)]

    trace = [{"uplink": uplink(), "downlinks": [d() for d in downlinks], "rttNoise": noise(8),
              "lossNoise": noise(0.004), "jitterNoise": noise(0.005)} for _ in range(steps)]
    return conditions, trace


def fair_share(total, demands):
    """Max-min fair split of a shared uplink."""
    out = [0.0] * len(demands)
    left = total
    for rank, index in enumerate(sorted(range(len(demands)), key=lambda i: demands[i])):
        out[index] = min(demands[index], left / (len(demands) - rank))
        left -= out[index]
    return out


def update_estimates(previous, sample):
    out = []
    for i, downlink in enumerate(sample["downlinks"]):
        actual = min(downlink, sample["uplink"] / len(sample["downlinks"]))
        start = min(INITIAL_ESTIMATE, actual) if previous is None else previous[i]
        out.append(start + (RAMP_UP if actual > start else BACK_OFF) * (actual - start))
    return out


def play_interval(levels, sample, estimates, conditions):
    targets = [BITRATES[l] for l in levels]
    delivered = fair_share(sample["uplink"], [min(t, sample["downlinks"][i]) for i, t in enumerate(targets)])
    viewers = []
    for i, target in enumerate(targets):
        ratio = delivered[i] / target
        queue = 1 - ratio
        loss = max(0.0, conditions["loss"] + 0.015 * queue + sample["lossNoise"][i])
        viewers.append({
            "headroom": estimates[i] / target, "estimate": estimates[i], "target": target, "delivery": ratio,
            "rtt": max(1.0, conditions["rttMs"] + 260 * queue + sample["rttNoise"][i]), "loss": loss,
            "jitter": max(0.0, 0.01 + 0.08 * queue + sample["jitterNoise"][i]),
            "impairment": clamp((0.85 - ratio) / 0.5 + loss * 2, 0.0, 1.0),
        })
    return {"viewers": viewers, "capacity": min(sample["uplink"], sum(sample["downlinks"])),
            "impairment": max(v["impairment"] for v in viewers)}
