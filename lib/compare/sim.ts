/** One two-second adaptation cycle: what was delivered, and what the browser would measure. */
import { QUALITY_LEVELS } from "../levels";
import type { PeerTelemetry } from "../types";
import type { LinkSample, Scenario } from "./trace";

export type Conditions = Pick<Scenario, "rttMs" | "loss">;

const RAMP_UP = 0.12;
const BACK_OFF = 0.55;
const INITIAL_ESTIMATE = 1_000_000;

const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

/** Max-min fair split of a shared uplink among viewers with the given demands. */
export function fairShare(total: number, demands: number[]) {
  const out = demands.map(() => 0);
  let left = total;
  demands.map((demand, index) => ({ demand, index })).sort((a, b) => a.demand - b.demand)
    .forEach(({ demand, index }, rank) => {
      out[index] = Math.min(demand, left / (demands.length - rank));
      left -= out[index];
    });
  return out;
}

/** Congestion-controller style capacity estimate, one per peer connection. */
export function updateEstimates(previous: number[] | undefined, sample: LinkSample) {
  return sample.downlinks.map((downlink, i) => {
    const actual = Math.min(downlink, sample.uplink / sample.downlinks.length);
    const from = previous?.[i] ?? Math.min(INITIAL_ESTIMATE, actual);
    return from + (actual > from ? RAMP_UP : BACK_OFF) * (actual - from);
  });
}

export function playInterval(levels: number[], sample: LinkSample, estimates: number[], scenario: Conditions) {
  const targets = levels.map((level) => QUALITY_LEVELS[level].videoBitrate);
  const delivered = fairShare(sample.uplink, targets.map((target, i) => Math.min(target, sample.downlinks[i])));
  const telemetry: PeerTelemetry[] = targets.map((target, i) => {
    const ratio = delivered[i] / target;
    const queue = 1 - ratio;
    const loss = Math.max(0, scenario.loss + 0.015 * queue + sample.lossNoise[i]);
    const jitter = Math.max(0, 0.01 + 0.08 * queue + sample.jitterNoise[i]);
    return {
      timestamp: 0, outboundBitrate: target, inboundBitrate: delivered[i], availableOutgoingBitrate: estimates[i],
      rtt: Math.max(1, scenario.rttMs + 260 * queue + sample.rttNoise[i]), packetLoss: loss, jitter,
      framesDropped: Math.round(60 * queue), framesDecoded: Math.round(60 * ratio), freezeCount: ratio < 0.55 ? 1 : 0,
      impairmentSeverity: clamp((0.85 - ratio) / 0.5 + loss * 2, 0, 1), jitterBufferDelay: jitter,
    };
  });
  return {
    telemetry,
    capacity: Math.min(sample.uplink, sample.downlinks.reduce((a, b) => a + b, 0)),
    delivered: delivered.reduce((a, b) => a + b, 0),
    requested: targets.reduce((a, b) => a + b, 0),
    impairment: Math.max(...telemetry.map((t) => t.impairmentSeverity ?? 0)),
  };
}
