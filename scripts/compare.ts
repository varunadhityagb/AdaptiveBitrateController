import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { DQN_NAMES, dqnController, fixedController, ppoController, qTableController, rateController, safetyController, type Controller } from "../lib/compare/controllers";
import { compare, EVAL_SEED_BASE, type ComparisonRow } from "../lib/compare/evaluate";
import { SCENARIOS, type ScenarioName } from "../lib/compare/trace";
import { DEFAULT_PROFILE } from "../lib/qlearning";
import { trainPolicy } from "../lib/qtrain";
import type { DqnPolicyArtifact, MlpPolicyArtifact, QTableArtifact, RewardMode } from "../lib/types";

const MODES: RewardMode[] = ["balanced", "quality", "stall-avoidant"];
const VIEWERS = [1, 2] as const;
const DQN_FILES = ["dqn_v1", "dqn_v2", "ddqn_v1", "ddqn_v2"].map((name) => `training/${name}.json`);
const read = <T>(path: string) => JSON.parse(readFileSync(path, "utf8")) as T;

function table(rows: ComparisonRow[]) {
  const percent = (x: number) => `${(x * 100).toFixed(1)}%`;
  const signed = (x: number) => `${x >= 0 ? "+" : ""}${x.toFixed(3)}`;
  const lines = [
    "| Method | Reward (±95% CI) | vs Safety, paired | Level | Delivered Mbps | Freeze | Switch | Overload | Unused | Fallback |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
  ];
  for (const { controller, metrics: m, rewardCi95, vsBaseline } of rows) {
    lines.push(`| ${controller} | ${m.reward.toFixed(3)} ±${rewardCi95.toFixed(3)} | ${signed(vsBaseline.mean)} ±${vsBaseline.ci95.toFixed(3)} | ${m.level.toFixed(2)} | ${m.deliveredMbps.toFixed(2)} | ${percent(m.freezeRate)} | ${percent(m.switchRate)} | ${percent(m.overloadRate)} | ${percent(m.underuse)} | ${percent(m.fallbackRate)} |`);
  }
  return lines.join("\n");
}

export async function main(argv: string[]) {
  const { values } = parseArgs({
    args: argv,
    options: {
      episodes: { type: "string", default: "100" },
      steps: { type: "string", default: "200" },
      seed: { type: "string", default: String(EVAL_SEED_BASE) },
      scenario: { type: "string", multiple: true },
      qtable: { type: "string", multiple: true },
      ppo: { type: "string", multiple: true },
      dqn: { type: "string", multiple: true },
      only: { type: "string", multiple: true },
      out: { type: "string", default: "results" },
      embed: { type: "boolean", default: false },
    },
  });
  const scenarios = (values.scenario ?? Object.keys(SCENARIOS)) as ScenarioName[];
  const unknown = scenarios.find((name) => !(name in SCENARIOS));
  if (unknown) throw new Error(`Unknown scenario "${unknown}". Choose from: ${Object.keys(SCENARIOS).join(", ")}`);

  // --only limits the run to the named methods; the safety controller always runs as the baseline.
  const wanted = (name: string) => !values.only || name === safetyController.name || values.only.includes(name);
  const sources: string[] = [];
  const controllers: Controller[] = [fixedController(2), rateController(), safetyController].filter((c) => wanted(c.name));
  const networkFiles: { name: string; path: string; policy: MlpPolicyArtifact | DqnPolicyArtifact }[] = [];

  // Q-tables: files passed with --qtable win; any missing combination is trained with the app defaults.
  if (wanted("Q-table")) {
    const supplied = (values.qtable ?? []).map((path) => ({ path, policy: read<QTableArtifact>(path) }));
    const tables = new Map<string, QTableArtifact>();
    for (const viewers of VIEWERS) for (const mode of MODES) {
      const found = supplied.find(({ policy }) => policy.profile.viewers === viewers && policy.profile.rewardMode === mode);
      tables.set(`${viewers}|${mode}`, found?.policy ?? trainPolicy({ ...DEFAULT_PROFILE, viewers, rewardMode: mode }));
      sources.push(`Q-table ${viewers} viewer(s), ${mode}: ${found?.path ?? `trained now, app defaults, ${DEFAULT_PROFILE.episodes} steps, seed ${DEFAULT_PROFILE.seed}`}`);
    }
    controllers.push(qTableController((viewers, mode) => tables.get(`${viewers}|${mode}`)!));
  }

  /** Registers one exported network method, which needs a policy for both room sizes. */
  function network<T extends MlpPolicyArtifact | DqnPolicyArtifact>(
    name: string, files: { path: string; policy: T }[], make: (policyFor: (viewers: 1 | 2) => T) => Controller,
  ) {
    const byViewers = new Map<number, T>();
    for (const { path, policy } of files) {
      for (const viewers of policy.profile.viewers) byViewers.set(viewers, policy);
      sources.push(`${name} ${policy.profile.viewers.join("/")} viewer(s): ${path} (${policy.id})`);
      networkFiles.push({ name, path, policy });
    }
    const missing = VIEWERS.find((viewers) => !byViewers.has(viewers));
    if (missing) throw new Error(`No ${name} policy for ${missing} viewer(s); pass files for both room sizes`);
    controllers.push(make((viewers) => byViewers.get(viewers)!));
  }
  const load = <T>(paths: string[]) => paths.map((path) => ({ path, policy: read<T>(path) }));

  if (wanted("PPO")) {
    network("PPO", load<MlpPolicyArtifact>(values.ppo ?? ["training/policy_v1.json", "training/policy_v2.json"]), ppoController);
  }
  // DQN files passed with --dqn must exist; the default ones are included when they have been exported.
  const dqn = load<DqnPolicyArtifact>(values.dqn ?? DQN_FILES.filter((path) => existsSync(path)));
  for (const [algorithm, name] of Object.entries(DQN_NAMES)) {
    const files = dqn.filter(({ policy }) => policy.algorithm === algorithm);
    if (files.length && wanted(name)) network(name, files, (policyFor) => dqnController(name, policyFor));
  }
  const unmatched = values.only?.find((name) => !controllers.some((c) => c.name === name));
  if (unmatched) throw new Error(`No method named "${unmatched}" is available`);

  const options = { episodes: Number(values.episodes), steps: Number(values.steps), seed: Number(values.seed) };
  const rows = compare({ ...options, scenarios, viewers: [...VIEWERS], modes: MODES, baseline: safetyController.name, controllers });

  if (values.embed) {
    for (const { name, path, policy } of networkFiles) {
      const own = rows.filter((r) => r.controller === name && policy.profile.viewers.includes(r.viewers));
      const mean = (metric: keyof ComparisonRow["metrics"]) => own.reduce((sum, r) => sum + r.metrics[metric], 0) / own.length;
      const evaluation = {
        averageReward: mean("reward"), averageLevel: mean("level"), freezeRate: mean("freezeRate"),
        switchRate: mean("switchRate"), underutilization: mean("underuse"),
      };
      writeFileSync(path, JSON.stringify({ ...policy, evaluation }));
      console.log(`Wrote evaluation into ${path}`);
    }
  }

  const report = [
    "# Controller comparison",
    `${options.episodes} episodes of ${options.steps} two-second steps per cell, seeds from ${options.seed}. Reward is per step.`,
    sources.map((line) => `- ${line}`).join("\n"),
  ];
  for (const scenario of scenarios) for (const viewers of VIEWERS) for (const mode of MODES) {
    report.push(`## ${scenario}, ${viewers} viewer(s), ${mode}`,
      table(rows.filter((r) => r.scenario === scenario && r.viewers === viewers && r.mode === mode)));
  }
  const markdown = `${report.join("\n\n")}\n`;
  mkdirSync(values.out, { recursive: true });
  writeFileSync(`${values.out}/comparison.md`, markdown);
  writeFileSync(`${values.out}/comparison.json`, JSON.stringify({ ...options, sources, rows }, null, 2));
  console.log(markdown);
  console.log(`Saved ${values.out}/comparison.md and ${values.out}/comparison.json`);
}
