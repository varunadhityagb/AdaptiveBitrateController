/** Checks that the exported DQN files give the same Q-values here as in PyTorch.
 * training/export_policy.py records the fixture. */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { DqnPolicyArtifact } from "../types";
import { forward } from "./mlp";

const read = <T>(name: string) => JSON.parse(readFileSync(`training/${name}`, "utf8")) as T;
const fixture = read<Record<string, { observations: number[][]; qValues: number[][] }>>("dqn_parity_fixture.json");

describe("exported DQN policies", () => {
  it("covers both algorithms and both room sizes", () => {
    expect(Object.keys(fixture).sort()).toEqual(["ddqn_v1.json", "ddqn_v2.json", "dqn_v1.json", "dqn_v2.json"]);
  });

  it.each(Object.entries(fixture))("%s matches PyTorch", (name, { observations, qValues }) => {
    const policy = read<DqnPolicyArtifact>(name);
    expect(observations.length).toBeGreaterThan(0);
    observations.forEach((observation, i) => {
      const values = forward(policy.layers, observation, policy.activation);
      expect(values).toHaveLength(qValues[i].length);
      values.forEach((value, action) => expect(value).toBeCloseTo(qValues[i][action], 4));
    });
  });
});
