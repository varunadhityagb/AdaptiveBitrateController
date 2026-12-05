/** Turns raw telemetry into controller inputs. Shared by the host page and the comparison harness
 * so that both feed a policy exactly the same numbers. */
import { QUALITY_LEVELS } from "../levels";
import type { PeerTelemetry, RewardMode } from "../types";
import { OBS_SPEC, type ObsInput } from "./spec";

export interface ViewerHistory { deliveryHist: number[]; rttHist: number[] }

const deliveryOf = (t: PeerTelemetry) => t.outboundBitrate ? t.inboundBitrate / Math.max(t.outboundBitrate, 1) : 1;

export function pushHistory(history: ViewerHistory, t: PeerTelemetry): ViewerHistory {
  return {
    deliveryHist: [...history.deliveryHist, deliveryOf(t)].slice(-OBS_SPEC.historyLen),
    rttHist: [...history.rttHist, t.rtt].slice(-OBS_SPEC.historyLen),
  };
}

export function buildObsInput(
  telemetry: PeerTelemetry[], current: number[], switchAgesSec: number[], histories: ViewerHistory[], mode: RewardMode,
): ObsInput {
  const target = (index: number) => QUALITY_LEVELS[current[index]].videoBitrate;
  const viewers = telemetry.map((t, index) => ({
    headroom: t.availableOutgoingBitrate ? t.availableOutgoingBitrate / target(index) : 1,
    delivery: deliveryOf(t),
    rttMs: t.rtt, loss: t.packetLoss, jitterSec: t.jitter,
    freeze: (t.impairmentSeverity ?? 0) >= 0.25, level: current[index],
    switchAgeSec: switchAgesSec[index],
    deliveryHist: histories[index].deliveryHist, rttHist: histories[index].rttHist,
  }));
  const aggregateHeadroom = telemetry.reduce((sum, t, i) => sum + (t.availableOutgoingBitrate ?? target(i)), 0)
    / Math.max(current.reduce((sum, _, i) => sum + target(i), 0), 1);
  return { viewers, aggregateHeadroom, mode };
}

/** Lowers each requested level to the highest one the source supports. */
export function capLevels(levels: number[], allowed: number[]) {
  return levels.map((level) => Math.max(...allowed.filter((id) => id <= level), allowed[0]));
}
