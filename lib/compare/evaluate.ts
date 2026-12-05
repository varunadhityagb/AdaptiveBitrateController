/** The standard comparison: same traces, same decision cycle, same reward, same metrics. */
import { QUALITY_LEVELS } from "../levels";
import { capLevels, pushHistory, type ViewerHistory } from "../policy/inputs";
import { rewardFor } from "../qlearning";
import type { RewardMode } from "../types";
import type { Controller } from "./controllers";
import { playInterval, updateEstimates, type Conditions } from "./sim";
import { generateTrace, SCENARIOS, type LinkSample, type ScenarioName } from "./trace";

/** Held-out seeds. Do not tune or train any method on them. */
export const EVAL_SEED_BASE = 90_000;
const STEP_SEC = 2;
const FREEZE_THRESHOLD = 0.5;

export const METRICS = ["reward", "level", "deliveredMbps", "freezeRate", "switchRate", "overloadRate", "underuse", "fallbackRate"] as const;
export type Metrics = Record<(typeof METRICS)[number], number>;

/** Runs one episode and returns per-decision averages. */
export function runEpisode(
  controller: Controller, trace: LinkSample[], scenario: Conditions, mode: RewardMode,
  allowed: number[] = QUALITY_LEVELS.map((level) => level.id),
): Metrics {
  const viewers = trace[0].downlinks.length as 1 | 2;
  const decide = controller.start();
  let current = Array(viewers).fill(allowed[0]) as number[];
  const lastSwitch = Array(viewers).fill(0) as number[];
  let histories: ViewerHistory[] = current.map(() => ({ deliveryHist: [], rttHist: [] }));
  let estimates = updateEstimates(undefined, trace[0]);
  let played = playInterval(current, trace[0], estimates, scenario);
  const total = Object.fromEntries(METRICS.map((name) => [name, 0])) as Metrics;

  // The controller sees interval t-1 and is scored on interval t, so it never sees the future.
  for (let t = 1; t < trace.length; t++) {
    histories = histories.map((history, i) => pushHistory(history, played.telemetry[i]));
    const choice = decide({
      telemetry: played.telemetry, current, histories, allowed, viewers, mode,
      switchAgesSec: lastSwitch.map((at) => (t - at) * STEP_SEC),
    });
    const next = capLevels(choice.levels, allowed);
    estimates = updateEstimates(estimates, trace[t]);
    played = playInterval(next, trace[t], estimates, scenario);
    next.forEach((level, i) => { if (level !== current[i]) lastSwitch[i] = t; });

    total.reward += rewardFor(next, current, played.capacity, played.impairment, mode);
    total.level += next.reduce((a, b) => a + b, 0) / viewers;
    total.deliveredMbps += played.delivered / viewers / 1e6;
    total.freezeRate += played.impairment >= FREEZE_THRESHOLD ? 1 : 0;
    total.switchRate += next.some((level, i) => level !== current[i]) ? 1 : 0;
    total.overloadRate += played.requested > played.capacity * 1.05 ? 1 : 0;
    total.underuse += Math.max(0, played.capacity - played.requested) / played.capacity;
    total.fallbackRate += choice.fallback ? 1 : 0;
    current = next;
  }
  for (const name of METRICS) total[name] /= trace.length - 1;
  return total;
}

export function meanAndCi(values: number[]) {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / Math.max(values.length - 1, 1);
  return { mean, ci95: 1.96 * Math.sqrt(variance / values.length) };
}

export interface ComparisonRow {
  scenario: ScenarioName; viewers: 1 | 2; mode: RewardMode; controller: string;
  metrics: Metrics; rewardCi95: number;
  /** Per-episode reward difference from the baseline on the same trace. */
  vsBaseline: { mean: number; ci95: number };
}

export interface ComparisonOptions {
  controllers: Controller[]; baseline: string; scenarios: ScenarioName[]; viewers: (1 | 2)[]; modes: RewardMode[];
  episodes: number; steps: number; seed: number;
}

export function compare(options: ComparisonOptions): ComparisonRow[] {
  const baseline = options.controllers.find((c) => c.name === options.baseline);
  if (!baseline) throw new Error(`Unknown baseline "${options.baseline}"`);
  if (options.episodes < 2 || options.steps < 2) throw new Error("Use at least 2 episodes and 2 steps");
  const rows: ComparisonRow[] = [];
  for (const scenario of options.scenarios) for (const viewers of options.viewers) {
    const traces = Array.from({ length: options.episodes }, (_, i) =>
      generateTrace(SCENARIOS[scenario], viewers, options.steps, options.seed + i));
    for (const mode of options.modes) {
      const run = (controller: Controller) => traces.map((trace) => runEpisode(controller, trace, SCENARIOS[scenario], mode));
      const reference = run(baseline);
      for (const controller of options.controllers) {
        const episodes = controller === baseline ? reference : run(controller);
        const metrics = Object.fromEntries(METRICS.map((name) => [name, meanAndCi(episodes.map((e) => e[name])).mean])) as Metrics;
        rows.push({
          scenario, viewers, mode, controller: controller.name, metrics,
          rewardCi95: meanAndCi(episodes.map((e) => e.reward)).ci95,
          vsBaseline: meanAndCi(episodes.map((e, i) => e.reward - reference[i].reward)),
        });
      }
    }
  }
  return rows;
}
