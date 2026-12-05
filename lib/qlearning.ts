import { QUALITY_LEVELS, REWARD_WEIGHTS } from "./levels";
import { safetyDecision } from "./policy/safety";
import type { DiscreteState, PeerTelemetry, PolicyProfile, QTableArtifact } from "./types";

export const DEFAULT_PROFILE: PolicyProfile = {
  id: "wide-range", name: "Wide range", rewardMode: "balanced", episodes: 1_000_000, seed: 42,
  minBandwidth: 200_000, maxBandwidth: 20_000_000, volatility: 0.2, latency: 55, loss: 0.006, viewers: 2,
};

const bins = (value: number, edges: number[]) => edges.findIndex((edge) => value < edge) === -1
  ? edges.length
  : edges.findIndex((edge) => value < edge);

export function discretizeState(
  peers: PeerTelemetry[],
  current: number[],
  secondsSinceSwitch: number,
): DiscreteState {
  const target = QUALITY_LEVELS[current[0] ?? 0].videoBitrate;
  const capacityFor = (peer: PeerTelemetry, index: number) => {
    const neutral = QUALITY_LEVELS[current[index] ?? 0].videoBitrate;
    const estimates = [peer.availableOutgoingBitrate, peer.networkDownlink ? peer.networkDownlink * 1_000_000 : undefined]
      .filter((value): value is number => Boolean(value && value > 0));
    return estimates.length ? Math.min(...estimates) : neutral;
  };
  const headrooms = peers.map((peer, index) => {
    const peerTarget = QUALITY_LEVELS[current[index] ?? current[0] ?? 0].videoBitrate;
    return capacityFor(peer, index) / peerTarget;
  });
  const deliveries = peers.map((peer) => {
    if (!peer.outboundBitrate || !peer.inboundBitrate) return 1;
    return peer.inboundBitrate / peer.outboundBitrate;
  });
  const totalAvailable = peers.reduce((sum, peer, index) => sum + capacityFor(peer, index), 0);
  const totalTarget = current.reduce((sum, level) => sum + QUALITY_LEVELS[level].videoBitrate, 0) || target;
  return {
    headroom: bins(headrooms.length ? Math.min(...headrooms) : 1, [0.75, 1, 1.5, 2.5]),
    delivery: bins(deliveries.length ? Math.min(...deliveries) : 1, [0.5, 0.75, 0.9, 1.1]),
    rtt: bins(Math.max(...peers.map((peer) => peer.rtt), 0), [75, 150, 300]),
    loss: bins(Math.max(...peers.map((peer) => peer.packetLoss), 0), [0.01, 0.03, 0.08]),
    jitter: bins(Math.max(...peers.map((peer) => peer.jitter), 0), [0.03, 0.075]),
    freeze: peers.some((peer) => (peer.impairmentSeverity ?? 0) >= 0.25) ? 1 : 0,
    currentA: current[0] ?? 0,
    currentB: current[1] ?? 0,
    switchAge: bins(secondsSinceSwitch, [4, 10]),
    aggregateHeadroom: bins(totalAvailable / totalTarget, [0.75, 1, 1.5, 2.5]),
  };
}

export function stateKey(state: DiscreteState) {
  return [state.headroom, state.delivery, state.rtt, state.loss, state.jitter, state.freeze,
    state.currentA, state.currentB, state.switchAge, state.aggregateHeadroom].join("|");
}

export function encodeAction(a: number, b: number, viewers: 1 | 2) {
  return viewers === 1 ? a : a * QUALITY_LEVELS.length + b;
}

export function decodeAction(action: number, viewers: 1 | 2): number[] {
  return viewers === 1 ? [action] : [Math.floor(action / QUALITY_LEVELS.length), action % QUALITY_LEVELS.length];
}

export function rewardFor(
  levels: number[], previous: number[], capacity: number, impairment: boolean | number, mode: PolicyProfile["rewardMode"],
) {
  const w = REWARD_WEIGHTS[mode];
  const targets = levels.map((level) => QUALITY_LEVELS[level].videoBitrate);
  const requested = targets.reduce((a, b) => a + b, 0);
  const quality = levels.reduce((sum, level) => sum + level / (QUALITY_LEVELS.length - 1), 0) / levels.length;
  const switches = levels.reduce((sum, level, index) => sum + Math.abs(level - (previous[index] ?? 0)) / 4, 0) / levels.length;
  const underuse = Math.max(0, capacity - requested) / Math.max(capacity, 1);
  const overloadRatio = Math.max(0, requested - capacity) / Math.max(capacity, 1);
  const overloadSeverity = Math.min(1, Math.max(0, overloadRatio - 0.05) / 0.45);
  const measuredSeverity = typeof impairment === "boolean" ? (impairment ? 1 : 0) : Math.min(1, Math.max(0, impairment));
  const impairmentPenalty = w.freeze * Math.max(measuredSeverity, overloadSeverity);
  return w.quality * quality - impairmentPenalty - w.switching * switches - w.underuse * underuse;
}

export function mulberry32(seed: number) {
  return () => {
    let t = seed += 0x6d2b79f5;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function selectAction(policy: QTableArtifact | undefined, state: DiscreteState, viewers: 1 | 2, mode: PolicyProfile["rewardMode"] = "balanced") {
  const values = policy?.qTable[stateKey(state)] ?? [];
  // An exact zero marks an action that was never tried. It must not beat tried actions with negative values.
  const best = values.reduce((found, value, index) => Math.abs(value) > 1e-7 && (found < 0 || value > values[found]) ? index : found, -1);
  if (best >= 0) return { levels: decodeAction(best, viewers), qValue: values[best], fallback: false };
  return safetyDecision(state, viewers, mode);
}
