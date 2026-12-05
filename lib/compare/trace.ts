/** Seeded network traces. A trace is generated before any controller runs and does not depend on
 * actions, so every method is scored on identical conditions. Regimes follow training/network_sim.py. */
import { mulberry32 } from "../qlearning";

type Regime = "excellent" | "good" | "fair" | "poor" | "very_poor";

// mean Mbps, standard deviation, minimum and maximum duration in seconds
const REGIMES: Record<Regime, [number, number, number, number]> = {
  excellent: [18, 3, 8, 20], good: [8, 1.5, 6, 18], fair: [3.5, 1, 5, 15], poor: [1.2, 0.4, 4, 12], very_poor: [0.4, 0.15, 3, 8],
};
const NAMES = Object.keys(REGIMES) as Regime[];
const TRANSITIONS: Record<Regime, number[]> = {
  excellent: [0.55, 0.35, 0.08, 0.01, 0.01], good: [0.2, 0.45, 0.25, 0.08, 0.02], fair: [0.05, 0.25, 0.4, 0.22, 0.08],
  poor: [0.01, 0.07, 0.27, 0.45, 0.2], very_poor: [0.01, 0.02, 0.12, 0.35, 0.5],
};

export interface Scenario { regimes: Regime[]; dropProb: number; spikeProb: number; rttMs: number; loss: number }

export const SCENARIOS = {
  mixed: { regimes: NAMES, dropProb: 0.02, spikeProb: 0.03, rttMs: 40, loss: 0 },
  broadband: { regimes: ["excellent", "good"], dropProb: 0.01, spikeProb: 0.02, rttMs: 30, loss: 0 },
  mobile: { regimes: ["good", "fair", "poor"], dropProb: 0.04, spikeProb: 0.03, rttMs: 90, loss: 0.005 },
  unstable: { regimes: NAMES, dropProb: 0.12, spikeProb: 0.08, rttMs: 70, loss: 0.01 },
} satisfies Record<string, Scenario>;

export type ScenarioName = keyof typeof SCENARIOS;

export interface LinkSample { uplink: number; downlinks: number[]; rttNoise: number[]; lossNoise: number[]; jitterNoise: number[] }

const STEP_SEC = 2;

function gaussian(random: () => number) {
  return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
}

function pick(weights: number[], random: () => number) {
  let r = random() * weights.reduce((a, b) => a + b, 0);
  const index = weights.findIndex((weight) => (r -= weight) < 0);
  return index === -1 ? weights.length - 1 : index;
}

function link(scenario: Scenario, random: () => number) {
  const duration = (regime: Regime) => REGIMES[regime][2] + random() * (REGIMES[regime][3] - REGIMES[regime][2]);
  let regime = scenario.regimes[Math.floor(random() * scenario.regimes.length)];
  let left = duration(regime);
  return () => {
    left -= STEP_SEC;
    if (left <= 0) {
      regime = NAMES[pick(NAMES.map((name, i) => scenario.regimes.includes(name) ? TRANSITIONS[regime][i] : 0), random)];
      left = duration(regime);
    }
    let mbps = REGIMES[regime][0] + gaussian(random) * REGIMES[regime][1];
    const r = random();
    if (r < scenario.dropProb) mbps *= 0.05 + random() * 0.25;
    else if (r < scenario.dropProb + scenario.spikeProb) mbps *= 1.5 + random() * 0.7;
    return Math.max(0.05, mbps) * 1e6;
  };
}

function assemble(makeLink: () => () => number, random: () => number, viewers: 1 | 2, steps: number): LinkSample[] {
  const uplink = makeLink();
  const downlinks = Array.from({ length: viewers }, makeLink);
  const noise = (scale: number) => downlinks.map(() => gaussian(random) * scale);
  return Array.from({ length: steps }, () => ({
    uplink: uplink(), downlinks: downlinks.map((next) => next()),
    rttNoise: noise(8), lossNoise: noise(0.004), jitterNoise: noise(0.005),
  }));
}

export function generateTrace(scenario: Scenario, viewers: 1 | 2, steps: number, seed: number): LinkSample[] {
  const random = mulberry32(seed);
  return assemble(() => link(scenario, random), random, viewers, steps);
}

/** The training distribution: capacity levels drawn log-uniformly from a range. It is deliberately not
 * one of the evaluation scenarios. training/network_sim.py implements the same distribution. */
export interface TrainingRange { minBandwidth: number; maxBandwidth: number; volatility: number; latency: number; loss: number }

const DROP_PROB = 0.04;
const SPIKE_PROB = 0.03;

function rangeLink(range: TrainingRange, random: () => number) {
  let base = 0, left = 0;
  return () => {
    left -= STEP_SEC;
    if (left <= 0) {
      base = range.minBandwidth * (range.maxBandwidth / range.minBandwidth) ** random();
      left = 4 + random() * 16;
    }
    let value = base * (1 + gaussian(random) * range.volatility);
    const r = random();
    if (r < DROP_PROB) value *= 0.05 + random() * 0.25;
    else if (r < DROP_PROB + SPIKE_PROB) value *= 1.5 + random() * 0.7;
    return Math.max(50_000, value);
  };
}

/** One training episode: its trace, plus a base RTT and loss that vary from episode to episode. */
export function generateTrainingEpisode(range: TrainingRange, viewers: 1 | 2, steps: number, seed: number) {
  const random = mulberry32(seed);
  const conditions = { rttMs: range.latency * (0.4 + random() * 1.8), loss: range.loss * random() * 2 };
  return { conditions, trace: assemble(() => rangeLink(range, random), random, viewers, steps) };
}
