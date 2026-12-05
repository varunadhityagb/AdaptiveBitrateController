/** Records what the TypeScript runtime computes for a fixed trace, so training/parity_test.py can check
 * the Python training environment against it. Regenerate with: UPDATE_PARITY=1 npm test */
import { readFileSync, writeFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { buildObs } from "../policy/spec";
import { DEFAULT_PROFILE, rewardFor } from "../qlearning";
import type { RewardMode } from "../types";
import type { Controller } from "./controllers";
import { buildObsInput } from "../policy/inputs";
import { runEpisode } from "./evaluate";
import { playInterval, updateEstimates } from "./sim";
import { generateTrainingEpisode } from "./trace";

const PATH = "training/parity_fixture.json";

function record(viewers: 1 | 2, mode: RewardMode, seed: number) {
  const { conditions, trace } = generateTrainingEpisode(DEFAULT_PROFILE, viewers, 12, seed);
  const actions = trace.slice(1).map((_, t) => Array.from({ length: viewers }, (_, i) => (Math.floor(t / 2) * 2 + i * 3 + 1) % 5));
  const observations: number[][] = [];
  let step = 0;
  const script: Controller = {
    name: "script",
    start: () => (o) => {
      observations.push(buildObs(buildObsInput(o.telemetry, o.current, o.switchAgesSec, o.histories, o.mode)));
      return { levels: actions[step++], fallback: false };
    },
  };
  runEpisode(script, trace, conditions, mode);
  // Rewards, step by step.
  let current = Array(viewers).fill(0) as number[];
  let estimates = updateEstimates(undefined, trace[0]);
  const rewards = actions.map((next, t) => {
    estimates = updateEstimates(estimates, trace[t + 1]);
    const played = playInterval(next, trace[t + 1], estimates, conditions);
    const reward = rewardFor(next, current, played.capacity, played.impairment, mode);
    current = next;
    return reward;
  });
  return { viewers, mode, conditions, trace, actions, observations, rewards };
}

describe("training parity fixture", () => {
  it("matches the current TypeScript simulator, observation builder and reward", () => {
    const current = [record(1, "balanced", 11), record(2, "quality", 12), record(2, "stall-avoidant", 13)];
    if (process.env.UPDATE_PARITY) writeFileSync(PATH, JSON.stringify(current));
    const saved = JSON.parse(readFileSync(PATH, "utf8"));
    expect(JSON.parse(JSON.stringify(current))).toEqual(saved);
  });
});
