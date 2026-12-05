/** Every method under comparison implements Controller. To add one (LinUCB, ...), write a
 * factory here that calls the same runtime function the host page uses, then register it in
 * scripts/compare.ts. */
import { QUALITY_LEVELS } from "../levels";
import { buildObsInput, type ViewerHistory } from "../policy/inputs";
import { decideDqn } from "../policy/dqn";
import { decidePpo } from "../policy/ppo";
import { decideQTable } from "../policy/qtable";
import { safetyDecision } from "../policy/safety";
import { discretizeState } from "../qlearning";
import type { DqnPolicyArtifact, MlpPolicyArtifact, PeerTelemetry, QTableArtifact, RewardMode } from "../types";

export interface Observation {
  telemetry: PeerTelemetry[];
  current: number[];
  switchAgesSec: number[];
  histories: ViewerHistory[];
  allowed: number[];
  viewers: 1 | 2;
  mode: RewardMode;
}

export interface Choice { levels: number[]; fallback: boolean }

export interface Controller {
  name: string;
  /** Called once per episode, so a controller that keeps state starts fresh each time. */
  start(): (observation: Observation) => Choice;
}

// The host page measures switch age from the most recent change on any viewer.
const sharedAge = (o: Observation) => Math.min(...o.switchAgesSec);

export const fixedController = (level: number): Controller => ({
  name: `Fixed ${QUALITY_LEVELS[level].name}`,
  start: () => (o) => ({ levels: o.current.map(() => level), fallback: false }),
});

export const rateController = (margin = 0.8): Controller => ({
  name: "Rate-based",
  start: () => (o) => ({
    levels: o.telemetry.map((t) => Math.max(0, ...QUALITY_LEVELS
      .filter((level) => level.videoBitrate <= (t.availableOutgoingBitrate ?? 0) * margin).map((level) => level.id))),
    fallback: false,
  }),
});

export const safetyController: Controller = {
  name: "Safety",
  start: () => (o) => ({
    levels: safetyDecision(discretizeState(o.telemetry, o.current, sharedAge(o)), o.viewers, o.mode).levels,
    fallback: false,
  }),
};

export const qTableController = (policyFor: (viewers: 1 | 2, mode: RewardMode) => QTableArtifact): Controller => ({
  name: "Q-table",
  start: () => (o) => {
    const result = decideQTable(policyFor(o.viewers, o.mode), o.telemetry, o.current, sharedAge(o), o.viewers, o.mode);
    return { levels: result.levels, fallback: result.source === "safety" };
  },
});

export const ppoController = (policyFor: (viewers: 1 | 2) => MlpPolicyArtifact): Controller => ({
  name: "PPO",
  start: () => (o) => {
    const input = buildObsInput(o.telemetry, o.current, o.switchAgesSec, o.histories, o.mode);
    const result = decidePpo(policyFor(o.viewers), input, o.telemetry, o.current, sharedAge(o), o.viewers,
      o.current.map(() => o.allowed));
    return { levels: result.levels, fallback: result.source === "safety" };
  },
});

export const DQN_NAMES: Record<DqnPolicyArtifact["algorithm"], string> = { dqn: "DQN", "double-dqn": "Double DQN" };

export const dqnController = (name: string, policyFor: (viewers: 1 | 2) => DqnPolicyArtifact): Controller => ({
  name,
  start: () => (o) => {
    const input = buildObsInput(o.telemetry, o.current, o.switchAgesSec, o.histories, o.mode);
    const result = decideDqn(policyFor(o.viewers), input, o.telemetry, o.current, sharedAge(o), o.viewers,
      o.current.map(() => o.allowed));
    return { levels: result.levels, fallback: result.source === "safety" };
  },
});
