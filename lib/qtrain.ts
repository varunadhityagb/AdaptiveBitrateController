/** Tabular Q-learning on the same simulator and decision cycle that the standard comparison uses. */
import { qTableController } from "./compare/controllers";
import { meanAndCi, runEpisode } from "./compare/evaluate";
import { playInterval, updateEstimates } from "./compare/sim";
import { generateTrainingEpisode } from "./compare/trace";
import { QUALITY_LEVELS } from "./levels";
import { decodeAction, discretizeState, mulberry32, rewardFor, stateKey } from "./qlearning";
import type { EvaluationSummary, PolicyProfile, QTableArtifact } from "./types";

const EPISODE_STEPS = 200;
const STEP_SEC = 2;
/** States seen fewer times than this are left out of the table, so the safety controller handles them. */
export const MIN_VISITS = 20;
export interface Tuning { learningRate: number; minLearningRate: number; decay: number; discount: number; minVisits: number }
/** Chosen on validation seeds (50000 and up). The step size for a state-action pair shrinks as
 * 1 / (1 + tries)^decay, down to minLearningRate. */
export const TUNING: Tuning = { learningRate: 1, minLearningRate: 0.01, decay: 0.7, discount: 0.8, minVisits: MIN_VISITS };

// Training seeds stay far away from the comparison's evaluation seeds (90000 and up).
const trainingSeed = (random: () => number) => 1_000_000 + Math.floor(random() * 1_000_000_000);

function maxIndex(values: number[], random: () => number) {
  const max = Math.max(...values);
  const candidates = values.flatMap((value, index) => value === max ? [index] : []);
  return candidates[Math.floor(random() * candidates.length)];
}

export function trainPolicy(
  profile: PolicyProfile, onProgress?: (episode: number, reward: number) => void, tuning: Tuning = TUNING,
): QTableArtifact {
  const random = mulberry32(profile.seed);
  const qTable: Record<string, number[]> = {};
  const visits: Record<string, number> = {};
  const tries: Record<string, number[]> = {};
  const actionCount = QUALITY_LEVELS.length ** profile.viewers;
  const row = (key: string) => qTable[key] ??= Array(actionCount).fill(0);
  const reportEvery = Math.max(1, Math.floor(profile.episodes / 100));

  // profile.episodes counts decisions; they are grouped into 200-step runs over fresh network conditions.
  let step = 0;
  while (step < profile.episodes) {
    const { conditions, trace } = generateTrainingEpisode(profile, profile.viewers, EPISODE_STEPS, trainingSeed(random));
    let current = Array(profile.viewers).fill(0) as number[];
    const lastSwitch = Array(profile.viewers).fill(0) as number[];
    let estimates = updateEstimates(undefined, trace[0]);
    let telemetry = playInterval(current, trace[0], estimates, conditions).telemetry;
    const stateAt = (t: number) => stateKey(discretizeState(telemetry, current, Math.min(...lastSwitch.map((at) => (t - at) * STEP_SEC))));
    let key = stateAt(1);

    for (let t = 1; t < trace.length && step < profile.episodes; t++, step++) {
      const values = row(key);
      const epsilon = Math.max(0.05, 1 - step / (profile.episodes * 0.8));
      const action = random() < epsilon ? Math.floor(random() * actionCount) : maxIndex(values, random);
      const next = decodeAction(action, profile.viewers);
      estimates = updateEstimates(estimates, trace[t]);
      const played = playInterval(next, trace[t], estimates, conditions);
      const reward = rewardFor(next, current, played.capacity, played.impairment, profile.rewardMode);
      next.forEach((level, i) => { if (level !== current[i]) lastSwitch[i] = t; });
      current = next;
      telemetry = played.telemetry;
      const nextKey = stateAt(t + 1);
      // The end of a run is a time limit, not a terminal state, so the value is still bootstrapped.
      const count = (tries[key] ??= Array(actionCount).fill(0))[action]++;
      const rate = Math.max(tuning.minLearningRate, tuning.learningRate / (1 + count) ** tuning.decay);
      values[action] += rate * (reward + tuning.discount * Math.max(...row(nextKey)) - values[action]);
      visits[key] = (visits[key] ?? 0) + 1;
      key = nextKey;
      if (step % reportEvery === 0) onProgress?.(step, reward);
    }
  }

  for (const key of Object.keys(qTable)) if ((visits[key] ?? 0) < tuning.minVisits) delete qTable[key];
  const artifact: QTableArtifact = {
    schemaVersion: 2, id: crypto.randomUUID(), createdAt: new Date().toISOString(), profile, levels: QUALITY_LEVELS, qTable,
    evaluation: { averageReward: 0, averageLevel: 0, freezeRate: 0, switchRate: 0, underutilization: 0 },
  };
  artifact.evaluation = evaluatePolicy(artifact);
  return artifact;
}

/** Greedy performance, with the live safety fallback, on fresh episodes from the training distribution. */
export function evaluatePolicy(policy: QTableArtifact, episodes = 20): EvaluationSummary {
  const { profile } = policy;
  const random = mulberry32(profile.seed + 7_919);
  const controller = qTableController(() => policy);
  const results = Array.from({ length: episodes }, () => {
    const { conditions, trace } = generateTrainingEpisode(profile, profile.viewers, EPISODE_STEPS, trainingSeed(random));
    return runEpisode(controller, trace, conditions, profile.rewardMode);
  });
  const mean = (name: "reward" | "level" | "freezeRate" | "switchRate" | "underuse") => meanAndCi(results.map((r) => r[name])).mean;
  return {
    averageReward: mean("reward"), averageLevel: mean("level"), freezeRate: mean("freezeRate"),
    switchRate: mean("switchRate"), underutilization: mean("underuse"),
  };
}
