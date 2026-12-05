import { describe, expect, it } from "vitest";
import { buildObsInput, capLevels, pushHistory } from "../policy/inputs";
import { fixedController, rateController, safetyController, type Controller } from "./controllers";
import { compare, runEpisode } from "./evaluate";
import { fairShare } from "./sim";
import { generateTrace, SCENARIOS, type LinkSample } from "./trace";

const flat = (uplink: number, downlinks: number[], steps = 20): LinkSample[] => Array.from({ length: steps }, () => ({
  uplink, downlinks, rttNoise: downlinks.map(() => 0), lossNoise: downlinks.map(() => 0), jitterNoise: downlinks.map(() => 0),
}));

describe("traces", () => {
  it("repeats for a seed and differs across seeds", () => {
    const trace = generateTrace(SCENARIOS.mixed, 2, 50, 1);
    expect(generateTrace(SCENARIOS.mixed, 2, 50, 1)).toEqual(trace);
    expect(generateTrace(SCENARIOS.mixed, 2, 50, 2)).not.toEqual(trace);
    expect(trace.every((s) => s.uplink > 0 && s.downlinks.length === 2)).toBe(true);
  });
});

describe("simulator", () => {
  it("gives a light viewer its demand and the rest to the heavy one", () => {
    expect(fairShare(10, [2, 20])).toEqual([2, 8]);
    expect(fairShare(10, [20, 2])).toEqual([8, 2]);
    expect(fairShare(10, [3, 4])).toEqual([3, 4]);
  });
});

describe("evaluation", () => {
  it("reports no freezes for a sustainable level and constant freezes for an overload", () => {
    const trace = flat(1_000_000, [1_000_000]);
    const low = runEpisode(fixedController(0), trace, SCENARIOS.broadband, "balanced");
    const ultra = runEpisode(fixedController(4), trace, SCENARIOS.broadband, "balanced");
    expect(low).toMatchObject({ freezeRate: 0, overloadRate: 0, level: 0 });
    expect(ultra).toMatchObject({ freezeRate: 1, overloadRate: 1, level: 4 });
    expect(low.reward).toBeGreaterThan(ultra.reward);
  });

  it("never shows a controller the interval it is about to be scored on", () => {
    const trace = [...flat(20_000_000, [20_000_000], 2), ...flat(100_000, [100_000], 1)];
    const seen: number[] = [];
    const spy: Controller = { name: "spy", start: () => (o) => { seen.push(o.telemetry[0].inboundBitrate / o.telemetry[0].outboundBitrate); return { levels: [0], fallback: false }; } };
    runEpisode(spy, trace, SCENARIOS.broadband, "balanced");
    expect(seen).toEqual([1, 1]);
  });

  it("caps choices to the levels the source supports", () => {
    expect(runEpisode(fixedController(4), flat(20_000_000, [20_000_000]), SCENARIOS.broadband, "balanced", [0, 1]).level).toBe(1);
    expect(capLevels([4, 0], [1, 2])).toEqual([2, 1]);
  });

  it("scores the baseline as exactly zero against itself and is reproducible", () => {
    const options = {
      controllers: [safetyController, rateController()], baseline: "Safety", scenarios: ["mixed" as const],
      viewers: [2 as const], modes: ["balanced" as const], episodes: 4, steps: 30, seed: 3,
    };
    const rows = compare(options);
    expect(rows[0].vsBaseline).toEqual({ mean: 0, ci95: 0 });
    expect(compare(options)).toEqual(rows);
  });
});

describe("shared policy inputs", () => {
  it("derives per-viewer and aggregate headroom from the current targets", () => {
    const telemetry = {
      timestamp: 0, outboundBitrate: 1_000_000, inboundBitrate: 500_000, availableOutgoingBitrate: 2_400_000, rtt: 50,
      packetLoss: 0, jitter: 0, framesDropped: 0, framesDecoded: 0, freezeCount: 0, jitterBufferDelay: 0,
    };
    const history = pushHistory({ deliveryHist: [1, 1, 1, 1], rttHist: [] }, telemetry);
    expect(history).toEqual({ deliveryHist: [1, 1, 1, 0.5], rttHist: [50] });
    const input = buildObsInput([telemetry], [2], [6], [history], "quality");
    expect(input.viewers[0]).toMatchObject({ headroom: 2, delivery: 0.5, switchAgeSec: 6, level: 2, freeze: false });
    expect(input.aggregateHeadroom).toBe(2);
  });
});
