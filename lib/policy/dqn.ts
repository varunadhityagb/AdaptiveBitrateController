import { QUALITY_LEVELS } from "../levels";
import { decodeAction, discretizeState } from "../qlearning";
import type { DqnPolicyArtifact, PeerTelemetry, RewardMode } from "../types";
import { forward, maskedArgmax } from "./mlp";
import type { Decision } from "./qtable";
import { isUnsafeJump, safetyDecision } from "./safety";
import { buildObs, type ObsInput } from "./spec";

/** Runs an exported DQN policy for one decision cycle: the highest-valued joint action whose levels
 * the source supports for every viewer, guarded the same way as PPO. */
export function decideDqn(
  artifact: DqnPolicyArtifact, input: ObsInput, telemetry: PeerTelemetry[],
  current: number[], switchAgeSec: number, viewers: 1 | 2,
  allowedLevels: number[][], // per-viewer list of source-capability-masked level ids
): Decision {
  const values = forward(artifact.layers, buildObs(input), artifact.activation);
  const actions = QUALITY_LEVELS.length ** viewers;
  if (values.length !== actions) {
    throw new Error(`DQN policy "${artifact.id}" has ${values.length} actions, but ${viewers} viewer(s) need ${actions}`);
  }
  const mask = values.map((_, action) => decodeAction(action, viewers)
    .every((level, v) => allowedLevels[v]?.includes(level) ?? true));
  const best = maskedArgmax(values, mask);
  const levels = decodeAction(best, viewers);

  const state = discretizeState(telemetry, current, switchAgeSec);
  if (isUnsafeJump(current, levels, state.freeze === 1)) {
    const safe = safetyDecision(state, viewers, input.mode as RewardMode);
    return { levels: safe.levels, qValue: undefined, source: "safety", state };
  }
  return { levels, qValue: values[best], source: "dqn", state };
}
