import { describe, expect, it } from "vitest";
import { encodeAction } from "../qlearning";
import type { DqnPolicyArtifact, PeerTelemetry, RewardMode } from "../types";
import { decideDqn } from "./dqn";
import { OBS_SPEC, type ViewerRaw } from "./spec";

/** A one-layer policy with zero weights, so its Q-values equal `values` for any observation. */
function policy(values: number[]): DqnPolicyArtifact {
  return {
    schemaVersion: 3, kind: "dqn", algorithm: "dqn", activation: "relu", id: "test", createdAt: "2026-01-01T00:00:00.000Z",
    profile: { name: "Test DQN", rewardModes: ["balanced"], viewers: [values.length === 5 ? 1 : 2] },
    obsSpec: OBS_SPEC as DqnPolicyArtifact["obsSpec"],
    layers: [{ W: values.map(() => Array(OBS_SPEC.features.length).fill(0)), b: values }],
    evaluation: { averageReward: 0, averageLevel: 0, freezeRate: 0, switchRate: 0, underutilization: 0 },
  };
}

/** Q-values for `viewers` that are -10 everywhere except the listed level combinations. */
function ranked(viewers: 1 | 2, ...best: number[][]) {
  const values = Array(5 ** viewers).fill(-10) as number[];
  best.forEach((levels, rank) => { values[encodeAction(levels[0], levels[1] ?? 0, viewers)] = 10 - rank; });
  return values;
}

const telemetry: PeerTelemetry = {
  timestamp: 1, outboundBitrate: 900_000, inboundBitrate: 880_000, availableOutgoingBitrate: 2_000_000,
  rtt: 60, packetLoss: 0, jitter: 0.01, framesDropped: 0, framesDecoded: 60, freezeCount: 0, jitterBufferDelay: 0.1,
};
const frozen: PeerTelemetry = { ...telemetry, impairmentSeverity: 0.5 };

const viewer: ViewerRaw = {
  headroom: 1.5, delivery: 1, rttMs: 60, loss: 0, jitterSec: 0.01, freeze: false, level: 2, switchAgeSec: 6,
  deliveryHist: [], rttHist: [],
};

const ALL = [0, 1, 2, 3, 4];

function decide(
  values: number[], current: number[], allowed: number[][],
  { sample = telemetry, mode = "balanced" }: { sample?: PeerTelemetry; mode?: RewardMode } = {},
) {
  const viewers = current.length as 1 | 2;
  return decideDqn(policy(values), { viewers: current.map(() => viewer), aggregateHeadroom: 1.5, mode },
    current.map(() => sample), current, 6, viewers, allowed);
}

describe("decideDqn", () => {
  it("takes the highest-valued level for one viewer", () => {
    expect(decide(ranked(1, [4], [2]), [2], [ALL])).toMatchObject({ levels: [4], source: "dqn", qValue: 10 });
  });

  it("decodes a joint action as a * 5 + b", () => {
    const values = Array(25).fill(0) as number[];
    values[3 * 5 + 1] = 1;
    expect(decide(values, [2, 2], [ALL, ALL]).levels).toEqual([3, 1]);
  });

  it("takes the best joint action whose levels are all allowed, and reports its value", () => {
    const result = decide(ranked(2, [4, 0], [0, 4], [1, 2]), [2, 2], [[0, 1, 2], [0, 1, 2]]);
    expect(result).toMatchObject({ levels: [1, 2], qValue: 8 });
  });

  it("masks each viewer by its own allowed list", () => {
    expect(decide(ranked(2, [0, 4], [4, 0]), [2, 2], [ALL, [0, 1]]).levels).toEqual([4, 0]);
  });

  it("rejects a policy built for the other room size", () => {
    expect(() => decide(ranked(1, [2]), [2, 2], [ALL, ALL])).toThrow(/25/);
  });

  it("hands a jump of more than two levels during a freeze to the safety controller", () => {
    const result = decide(ranked(1, [0]), [4], [ALL], { sample: frozen, mode: "stall-avoidant" });
    expect(result).toMatchObject({ levels: [2], source: "safety" });
    expect(result.qValue).toBeUndefined();
  });

  it("guards both viewers when only one jumps too far", () => {
    expect(decide(ranked(2, [0, 0]), [4, 0], [ALL, ALL], { sample: frozen })).toMatchObject({ levels: [3, 0], source: "safety" });
  });
});
