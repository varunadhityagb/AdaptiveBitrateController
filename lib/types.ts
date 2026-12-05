export type Role = "host" | "viewer";
export type RewardMode = "balanced" | "quality" | "stall-avoidant";

export interface QualityLevel {
  id: number;
  name: string;
  videoBitrate: number;
  audioBitrate: number;
  height: number;
  frameRate: number;
}

export interface PeerTelemetry {
  timestamp: number;
  outboundBitrate: number;
  inboundBitrate: number;
  availableOutgoingBitrate?: number;
  rtt: number;
  packetLoss: number;
  jitter: number;
  framesDropped: number;
  framesDecoded: number;
  frameDropRate?: number;
  freezeCount: number;
  freezeDuration?: number;
  impairmentSeverity?: number;
  jitterBufferDelay: number;
  networkType?: string;
  networkDownlink?: number;
  networkRtt?: number;
  qualityLimitationReason?: string;
}

export interface DiscreteState {
  headroom: number;
  delivery: number;
  rtt: number;
  loss: number;
  jitter: number;
  freeze: number;
  currentA: number;
  currentB: number;
  switchAge: number;
  aggregateHeadroom: number;
}

export interface PolicyProfile {
  id: string;
  name: string;
  rewardMode: RewardMode;
  episodes: number;
  seed: number;
  minBandwidth: number;
  maxBandwidth: number;
  volatility: number;
  latency: number;
  loss: number;
  viewers: 1 | 2;
}

export interface EvaluationSummary {
  averageReward: number;
  averageLevel: number;
  freezeRate: number;
  switchRate: number;
  underutilization: number;
}

export interface QTableArtifact {
  schemaVersion: 2;
  id: string;
  createdAt: string;
  profile: PolicyProfile;
  levels: QualityLevel[];
  qTable: Record<string, number[]>;
  evaluation: EvaluationSummary;
}

export type SignalPayload =
  | { type: "join" }
  // connectionId ties SDP and ICE to one negotiation, so messages left over from
  // a replaced peer connection are ignored.
  | { type: "offer"; sdp: RTCSessionDescriptionInit; connectionId: string }
  | { type: "answer"; sdp: RTCSessionDescriptionInit; connectionId: string }
  | { type: "ice"; candidate: RTCIceCandidateInit; connectionId: string }
  | { type: "leave" }
  | { type: "reconnect" }
  // The host's media source changed; the room stays open.
  | { type: "source-state"; state: SourceState }
  // The whole room has ended.
  | { type: "source-ended" };

export type SourceState = "live" | "audio-ended" | "video-ended" | "ended";

export interface SignalEnvelope {
  seq: number;
  senderId: string;
  targetId: string;
  payload: SignalPayload;
  createdAt: number;
}

export interface RoomSession {
  code: string;
  participantId: string;
  token: string;
  expiresAt: number;
}

export interface TrainingProgress {
  episode: number;
  total: number;
  reward: number;
}

export interface ObsSpecNormalization {
  headroomScale: number; rttMsScale: number; jitterSecScale: number;
  levelMax: number; switchAgeSecScale: number; aggregateHeadroomScale: number;
}

export interface ObsSpec {
  version: number; maxViewers: number; historyLen: number; actionLevels: number;
  rewardModes: RewardMode[]; features: string[]; normalization: ObsSpecNormalization;
  neutralSlot: Record<string, number>;
}

export interface MlpLayer { W: number[][]; b: number[]; }

export interface MlpPolicyProfile {
  name: string;
  rewardModes: RewardMode[];    // modes this single model was trained to serve
  viewers: (1 | 2)[];
  sourceSeed?: number;
}

export interface MlpPolicyArtifact {
  schemaVersion: 3;
  kind: "mlp";
  id: string;
  createdAt: string;
  profile: MlpPolicyProfile;
  obsSpec: ObsSpec;
  layers: MlpLayer[];
  evaluation: EvaluationSummary;
}

/** A Q-network exported from training/. It has its own `kind` so that builds without DQN support
 * reject the file instead of running it as PPO. One model serves one room size: 5 outputs for one
 * viewer, 25 joint actions for two (indexed as in encodeAction). */
export interface DqnPolicyArtifact extends Omit<MlpPolicyArtifact, "kind"> {
  kind: "dqn";
  algorithm: "dqn" | "double-dqn";
  activation: "relu";
}

// QTableArtifact keeps schemaVersion: 2 unchanged for backward compatibility;
// `kind` is optional there and defaults to "qtable" when absent.
export type PolicyArtifact = (QTableArtifact & { kind?: "qtable" }) | MlpPolicyArtifact | DqnPolicyArtifact;

export function isMlpPolicy(p: PolicyArtifact): p is MlpPolicyArtifact {
  return p.schemaVersion === 3 && (p as MlpPolicyArtifact).kind === "mlp";
}
export function isDqnPolicy(p: PolicyArtifact): p is DqnPolicyArtifact {
  return p.schemaVersion === 3 && (p as DqnPolicyArtifact).kind === "dqn";
}
export function isQTablePolicy(p: PolicyArtifact): p is QTableArtifact {
  return p.schemaVersion === 2;
}
