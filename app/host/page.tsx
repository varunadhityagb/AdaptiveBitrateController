"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Header } from "@/components/header";
import { Metric } from "@/components/metric";
import { useSignalPoll } from "@/hooks/use-signal-poll";
import { QUALITY_LEVELS, formatBitrate } from "@/lib/levels";
import { getDqnPolicyForMode, getMlpPolicyForMode, getPolicyForMode } from "@/lib/policy-storage";
import { buildObsInput, capLevels, pushHistory } from "@/lib/policy/inputs";
import { decideDqn } from "@/lib/policy/dqn";
import { decidePpo } from "@/lib/policy/ppo";
import { decideQTable, type Decision } from "@/lib/policy/qtable";
import { discretizeState, selectAction, stateKey } from "@/lib/qlearning";
import { createReconnector, RETRY_DELAYS_MS, type Reconnector } from "@/lib/reconnect";
import { createRoom, getIceServers, leaveRoom, sendSignal, SignalingError } from "@/lib/signaling-client";
import { sourceStateOf, watchSource } from "@/lib/source-state";
import type { DiscreteState, PeerTelemetry, RewardMode, RoomSession, SignalEnvelope, SourceState } from "@/lib/types";
import { applyQuality, collectTelemetry, supportedLevelIds } from "@/lib/webrtc";

interface PeerRuntime {
  id: string; connectionId: string; attempt: number; pc: RTCPeerConnection; channel?: RTCDataChannel; level: number; lastSwitch: number;
  local?: PeerTelemetry; remote?: PeerTelemetry; sample?: { at: number; bytes: number }; pendingIce: RTCIceCandidateInit[];
  deliveryHist: number[]; rttHist: number[];
}

interface DecisionRecord {
  id: number;
  at: Date;
  controller: string;
  source: "Q-table" | "PPO" | "DQN" | "Double DQN" | "Safety" | "Manual";
  state: DiscreteState;
  qValue?: number;
  transitions: { client: string; from: number; to: number }[];
  reason: string;
}

const SOURCE_LABELS: Record<Decision["source"], DecisionRecord["source"]> = { qtable: "Q-table", ppo: "PPO", dqn: "DQN", safety: "Safety", manual: "Manual" };

const HEADROOM_LABELS = ["<0.75×", "0.75–1×", "1–1.5×", "1.5–2.5×", "≥2.5×"];
const DELIVERY_LABELS = ["<50%", "50–75%", "75–90%", "90–110%", "≥110%"];
const RTT_LABELS = ["<75 ms", "75–150 ms", "150–300 ms", "≥300 ms"];
const LOSS_LABELS = ["<1%", "1–3%", "3–8%", "≥8%"];
const JITTER_LABELS = ["<30 ms", "30–75 ms", "≥75 ms"];
const SWITCH_AGE_LABELS = ["<4 s", "4–10 s", "≥10 s"];

function explainDecision(state: DiscreteState, from: number[], to: number[], source: DecisionRecord["source"], capped: boolean) {
  let reason: string;
  if (source === "Manual") reason = "Applied the host's manual quality override.";
  else if (source === "PPO") reason = "The exported PPO policy chose the highest-scoring allowed level for each viewer.";
  else if (source === "DQN" || source === "Double DQN") reason = `The exported ${source} policy chose the allowed level combination with the highest Q-value.`;
  else if (source === "Q-table") reason = "Matched this state in the trained table and chose the action with the highest Q-value.";
  else if (state.freeze) reason = "Recent freezing or frame drops triggered a safety downgrade.";
  else if (state.headroom === 0 || state.delivery <= 1) reason = "Delivery is below the current target, so quality was reduced or held.";
  else if (to.some((level, index) => level > from[index])) reason = "Stable delivery and sufficient headroom allowed an upward probe.";
  else if (to.some((level, index) => level < from[index])) reason = "Network headroom fell, so the controller reduced quality.";
  else reason = "Held the current levels to avoid an unnecessary quality switch.";
  return capped ? `${reason} The source's resolution or frame rate capped at least one action.` : reason;
}

const SOURCE_ENDED_MESSAGES: Record<Exclude<SourceState, "live">, string> = {
  "audio-ended": "The source audio stopped. Video is still streaming; choose a source again to restore audio.",
  "video-ended": "The source video stopped. Choose a new source to resume video.",
  ended: "The source stopped. Choose a new source to resume the stream.",
};
const ICE_FAILED_MESSAGE = "A network path could not be established for a viewer. Configure TURN for restrictive networks.";

const emptyMetric: PeerTelemetry = { timestamp: 0, outboundBitrate: 0, inboundBitrate: 0, rtt: 0, packetLoss: 0, jitter: 0, framesDropped: 0, framesDecoded: 0, freezeCount: 0, jitterBufferDelay: 0 };

export default function HostPage() {
  const preview = useRef<HTMLVideoElement>(null);
  const source = useRef<MediaStream | null>(null);
  const peers = useRef(new Map<string, PeerRuntime>());
  const [session, setSession] = useState<RoomSession | null>(null);
  const [peerRows, setPeerRows] = useState<PeerRuntime[]>([]);
  const [sourceName, setSourceName] = useState("No source selected");
  const [status, setStatus] = useState("Choose a source to begin");
  const [error, setError] = useState("");
  const [decisions, setDecisions] = useState<DecisionRecord[]>([]);
  const [persistent, setPersistent] = useState(true);
  const [controllerKind, setControllerKind] = useState<"qtable" | "ppo" | "dqn" | "ddqn" | "manual">("qtable");
  const [adaptationMode, setAdaptationMode] = useState<RewardMode>("balanced");
  const [manualLevel, setManualLevel] = useState(2);
  const [busy, setBusy] = useState("");
  const [capabilities, setCapabilities] = useState({ file: false, camera: false, screen: false });
  const iceServers = useRef<RTCIceServer[]>([]);
  const reconnector = useRef<Reconnector | null>(null);
  const unwatchSource = useRef<() => void>(() => {});
  const [sourceRevision, setSourceRevision] = useState(0);
  const [sourceState, setSourceState] = useState<SourceState>("live");

  useEffect(() => {
    const mediaPrototype = globalThis.HTMLMediaElement?.prototype as (HTMLMediaElement & { captureStream?: () => MediaStream; mozCaptureStream?: () => MediaStream }) | undefined;
    const timer = window.setTimeout(() => setCapabilities({
      file: Boolean(mediaPrototype?.captureStream || mediaPrototype?.mozCaptureStream), camera: Boolean(navigator.mediaDevices?.getUserMedia), screen: Boolean(navigator.mediaDevices?.getDisplayMedia),
    }), 0);
    return () => clearTimeout(timer);
  }, []);

  const syncPeers = () => setPeerRows([...peers.current.values()]);
  async function perform(label: string, action: () => Promise<void>) {
    if (busy) return;
    const started = performance.now();
    setBusy(label);
    // Give React a frame to render the pending label before a fast request can
    // complete, then keep the acknowledgement visible long enough to notice.
    await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
    try { await action(); } finally {
      const remaining = Math.max(0, 450 - (performance.now() - started));
      if (remaining) await new Promise((resolve) => setTimeout(resolve, remaining));
      setBusy("");
    }
  }

  async function restartPeers() {
    if (session) for (const id of [...peers.current.keys()]) { reconnector.current?.cancel(id); await createPeer(id); }
  }

  async function installStream(stream: MediaStream, name: string) {
    unwatchSource.current();
    source.current?.getTracks().forEach((track) => track.stop());
    source.current = stream; setSourceRevision((revision) => revision + 1); setSourceName(name); setError("");
    if (preview.current) { preview.current.srcObject = stream; preview.current.muted = true; await preview.current.play().catch(() => undefined); }
    setStatus("Source ready");
    await restartPeers();
  }

  async function chooseCamera() {
    try { await installStream(await navigator.mediaDevices.getUserMedia({ video: true, audio: true }), "Camera + microphone"); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Camera permission was denied"); }
  }
  async function chooseScreen() {
    try { await installStream(await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true }), "Screen share"); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Screen capture was cancelled"); }
  }
  async function chooseFile(file: File) {
    const video = preview.current;
    if (!video) return;
    // Replacing the element's media ends tracks captured from it; that is not the
    // source ending on its own.
    unwatchSource.current();
    const old = video.dataset.url; if (old) URL.revokeObjectURL(old);
    const url = URL.createObjectURL(file); video.dataset.url = url; video.srcObject = null; video.src = url; video.muted = false; video.controls = true;
    try {
      await video.play();
      const capture = (video as HTMLVideoElement & { captureStream?: () => MediaStream; mozCaptureStream?: () => MediaStream }).captureStream
        ?? (video as HTMLVideoElement & { mozCaptureStream?: () => MediaStream }).mozCaptureStream;
      if (!capture) throw new Error("This browser cannot capture local video playback. Try camera/screen or a desktop Chromium browser.");
      source.current?.getTracks().forEach((track) => track.stop());
      source.current = capture.call(video); setSourceName(file.name); setStatus("Source ready"); setError("");
      await restartPeers();
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Could not open this file"); }
    finally { setSourceRevision((revision) => revision + 1); }
  }

  async function beginRoom() {
    if (!source.current || sourceStateOf(source.current) === "ended") { setError("Select a source before creating a room."); return; }
    try {
      iceServers.current = await getIceServers();
      const room = await createRoom(); setSession(room); setPersistent(room.persistentSignaling); setStatus("Room is live");
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Could not create room"); }
  }

  const dropPeer = useCallback((viewerId: string) => {
    reconnector.current?.cancel(viewerId);
    peers.current.get(viewerId)?.pc.close(); peers.current.delete(viewerId); syncPeers();
  }, []);

  const createPeer = useCallback(async (viewerId: string) => {
    if (!session || !source.current) return;
    const stream = source.current;
    peers.current.get(viewerId)?.pc.close();
    const pc = new RTCPeerConnection({ iceServers: iceServers.current });
    const connectionId = crypto.randomUUID();
    const runtime: PeerRuntime = { id: viewerId, connectionId, attempt: reconnector.current?.attempts(viewerId) ?? 0, pc, level: 0, lastSwitch: Date.now(), pendingIce: [], deliveryHist: [], rttHist: [] };
    peers.current.set(viewerId, runtime);
    const superseded = () => peers.current.get(viewerId) !== runtime;
    stream.getTracks().forEach((track) => pc.addTrack(track, stream));
    const channel = pc.createDataChannel("telemetry", { ordered: true }); runtime.channel = channel;
    channel.onmessage = (event) => {
      try { const message = JSON.parse(event.data); if (message.type === "telemetry") runtime.remote = message.value; } catch { /* ignore malformed peer data */ }
    };
    pc.onicecandidate = (event) => {
      if (event.candidate && !superseded()) void sendSignal(session, viewerId, { type: "ice", candidate: event.candidate.toJSON(), connectionId })
        .catch(() => setError("Could not deliver an ICE candidate. Check the signaling service."));
    };
    pc.oniceconnectionstatechange = () => {
      if (superseded()) return;
      if (pc.iceConnectionState === "failed") setError(ICE_FAILED_MESSAGE);
      if (pc.iceConnectionState === "connected") setError((current) => current === ICE_FAILED_MESSAGE ? "" : current);
      syncPeers();
    };
    pc.onconnectionstatechange = () => {
      if (superseded()) return;
      setStatus(`Viewer ${viewerId.slice(-4)}: ${pc.connectionState}`);
      reconnector.current?.update(viewerId, pc.connectionState);
      syncPeers();
    };
    reconnector.current?.watch(viewerId);
    syncPeers();
    try {
      await sendSignal(session, viewerId, { type: "source-state", state: sourceStateOf(stream) });
      const offer = await pc.createOffer(); await pc.setLocalDescription(offer);
      if (!superseded()) await sendSignal(session, viewerId, { type: "offer", sdp: offer, connectionId });
    } catch (cause) {
      if (superseded()) return;
      // The signaling service answers 400 once the viewer is no longer in the room.
      if (cause instanceof SignalingError && cause.status === 400) { dropPeer(viewerId); return; }
      setError(cause instanceof Error ? cause.message : "WebRTC negotiation failed");
      reconnector.current?.fail(viewerId);
    }
  }, [dropPeer, session]);

  useEffect(() => {
    if (!session) return;
    const current = createReconnector({
      onRetry: (viewerId) => { setStatus(`Reconnecting viewer ${viewerId.slice(-4)}…`); void createPeer(viewerId); },
      onGiveUp: (viewerId) => { dropPeer(viewerId); setStatus(`Could not reconnect viewer ${viewerId.slice(-4)}. They can retry from their page.`); },
    });
    reconnector.current = current;
    return () => { current.cancelAll(); reconnector.current = null; };
  }, [createPeer, dropPeer, session]);

  useEffect(() => {
    const stream = source.current;
    if (!stream) return;
    let restart: number | undefined;
    let previous: SourceState | undefined;
    const publish = () => {
      const next = sourceStateOf(stream);
      if (next === previous) return;
      previous = next; setSourceState(next);
      if (session) for (const viewerId of peers.current.keys()) void sendSignal(session, viewerId, { type: "source-state", state: next })
        .catch(() => setError("Could not tell a viewer about the source change. Check the signaling service."));
    };
    publish();
    const unwatch = watchSource(stream, publish, () => {
      // Audio and video arrive as separate events; renegotiate once for both.
      window.clearTimeout(restart);
      restart = window.setTimeout(() => { for (const viewerId of [...peers.current.keys()]) void createPeer(viewerId); }, 100);
    });
    unwatchSource.current = unwatch;
    return () => { unwatch(); window.clearTimeout(restart); };
  }, [createPeer, session, sourceRevision]);

  const onSignal = useCallback(async (signal: SignalEnvelope) => {
    if (!session) return;
    try {
      if (signal.payload.type === "join" || signal.payload.type === "reconnect") {
        reconnector.current?.cancel(signal.senderId);
        await createPeer(signal.senderId);
        return;
      }
      if (signal.payload.type === "leave") { dropPeer(signal.senderId); return; }
      const peer = peers.current.get(signal.senderId);
      if (!peer) return;
      if (signal.payload.type === "answer" && signal.payload.connectionId === peer.connectionId) {
        await peer.pc.setRemoteDescription(signal.payload.sdp);
        for (const candidate of peer.pendingIce.splice(0)) await peer.pc.addIceCandidate(candidate);
      }
      if (signal.payload.type === "ice" && signal.payload.connectionId === peer.connectionId) {
        if (peer.pc.remoteDescription) await peer.pc.addIceCandidate(signal.payload.candidate); else peer.pendingIce.push(signal.payload.candidate);
      }
    } catch (cause) { setError(cause instanceof Error ? cause.message : "WebRTC negotiation failed"); }
  }, [createPeer, dropPeer, session]);
  useSignalPoll(session, onSignal);

  useEffect(() => {
    if (!session) return;
    const timer = window.setInterval(async () => {
      const active = [...peers.current.values()].filter((peer) => peer.pc.connectionState === "connected").slice(0, 2);
      // With no live video there is nothing to adapt, and zero bitrate would read as a bad network.
      if (!active.length || !source.current?.getVideoTracks().some((track) => track.readyState === "live")) return;
      for (const peer of active) {
        const sample = await collectTelemetry(peer.pc, "outbound", peer.sample); peer.sample = sample.sample; peer.local = sample.telemetry;
      }
      const telemetry = active.map((peer) => ({
        ...emptyMetric, ...peer.local, ...peer.remote,
        outboundBitrate: peer.local?.outboundBitrate ?? 0,
        inboundBitrate: peer.remote?.inboundBitrate ?? 0,
        availableOutgoingBitrate: peer.local?.availableOutgoingBitrate,
        rtt: Math.max(peer.local?.rtt ?? 0, peer.remote?.rtt ?? 0, peer.local?.networkRtt ?? 0, peer.remote?.networkRtt ?? 0),
        packetLoss: Math.max(peer.local?.packetLoss ?? 0, peer.remote?.packetLoss ?? 0),
        jitter: peer.remote?.jitter ?? peer.local?.jitter ?? 0,
      }));
      const current = active.map((peer) => peer.level);
      const age = Math.min(...active.map((peer) => (Date.now() - peer.lastSwitch) / 1000));
      const state = discretizeState(telemetry, current, age);
      const viewerCount = active.length as 1 | 2;
      active.forEach((peer, index) => Object.assign(peer, pushHistory(peer, telemetry[index])));
      const allowed = supportedLevelIds(source.current!);
      let decision: { levels: number[]; qValue?: number; source: Decision["source"]; name?: string };
      if (controllerKind === "manual") {
        decision = { levels: Array(viewerCount).fill(manualLevel) as number[], source: "manual" };
      } else if (controllerKind === "ppo" || controllerKind === "dqn" || controllerKind === "ddqn") {
        const input = () => buildObsInput(telemetry, current, active.map((peer) => (Date.now() - peer.lastSwitch) / 1000), active, adaptationMode);
        const allowedPerViewer = active.map(() => allowed);
        let result: Decision | undefined;
        let name: string | undefined;
        if (controllerKind === "ppo") {
          const policy = await getMlpPolicyForMode(viewerCount, adaptationMode);
          if (policy) result = decidePpo(policy, input(), telemetry, current, age, viewerCount, allowedPerViewer);
          name = policy?.profile.name;
        } else {
          const policy = await getDqnPolicyForMode(viewerCount, adaptationMode, controllerKind === "ddqn" ? "double-dqn" : "dqn");
          if (policy) result = decideDqn(policy, input(), telemetry, current, age, viewerCount, allowedPerViewer);
          name = policy?.profile.name;
        }
        decision = result ? { levels: result.levels, qValue: result.qValue, source: result.source, name }
          : { levels: selectAction(undefined, state, viewerCount, adaptationMode).levels, source: "safety" };
      } else {
        const policy = await getPolicyForMode(viewerCount, adaptationMode);
        const result = decideQTable(policy, telemetry, current, age, viewerCount, adaptationMode);
        decision = { levels: result.levels, qValue: result.qValue, source: result.source, name: policy?.profile.name };
      }
      const appliedLevels = controllerKind === "manual"
        ? active.map(() => manualLevel)
        : capLevels(active.map((_, index) => decision.levels[index] ?? 0), allowed);
      const capped = controllerKind !== "manual" && appliedLevels.some((level, index) => level !== decision.levels[index]);
      const fallback = decision.source === "safety";
      await Promise.all(active.map(async (peer, index) => {
        const desired = appliedLevels[index];
        if (desired !== peer.level) peer.lastSwitch = Date.now();
        peer.level = desired;
        await applyQuality(peer.pc, desired, source.current!.getVideoTracks()[0]?.getSettings().height, controllerKind === "manual");
        if (peer.channel?.readyState === "open") peer.channel.send(JSON.stringify({ type: "quality", level: desired, fallback, mode: controllerKind === "manual" ? "manual" : adaptationMode }));
      }));
      const sourceType = decision.source === "dqn" && controllerKind === "ddqn" ? "Double DQN" : SOURCE_LABELS[decision.source];
      const controller = decision.source === "manual" ? "Manual override"
        : decision.source === "safety" ? `${adaptationMode} safety controller`
        : decision.name ?? `${adaptationMode} ${sourceType}`;
      const record: DecisionRecord = {
        id: Date.now(), at: new Date(), controller, source: sourceType, state,
        qValue: sourceType === "Safety" || sourceType === "Manual" ? undefined : decision.qValue,
        transitions: active.map((peer, index) => ({ client: peer.id.slice(-4).toUpperCase(), from: current[index], to: appliedLevels[index] })),
        reason: explainDecision(state, current, appliedLevels, sourceType, capped),
      };
      setDecisions((history) => [record, ...history].slice(0, 12));
      syncPeers();
    }, 2000);
    return () => clearInterval(timer);
  }, [adaptationMode, controllerKind, manualLevel, session]);

  async function endRoom() {
    reconnector.current?.cancelAll();
    if (session) await leaveRoom(session).catch(() => undefined);
    peers.current.forEach((peer) => peer.pc.close()); peers.current.clear(); setSession(null); syncPeers(); setStatus("Room ended");
  }
  useEffect(() => () => { source.current?.getTracks().forEach((track) => track.stop()); peers.current.forEach((peer) => peer.pc.close()); }, []);

  return <main><Header /><div className="shell host-layout">
    <section><div className="eyebrow"><i /> SERVER MODE</div><h1 className="page-title">Broadcast from this device.</h1>
      <div className="video-stage"><video ref={preview} playsInline /><div className="video-badge">{sourceName}{sourceState === "ended" || sourceState === "video-ended" ? " · stopped" : ""}</div></div>
      {sourceState !== "live" && <p className="warning" role="alert">{SOURCE_ENDED_MESSAGES[sourceState]}{session ? " Viewers have been told." : ""}</p>}
      <div className="source-bar">{capabilities.file && <label className={`button ${busy ? "disabled" : ""}`}>{busy === "Opening file" ? "Opening file…" : "Local file"}<input disabled={Boolean(busy)} hidden type="file" accept="video/*" onChange={(e) => e.target.files?.[0] && void perform("Opening file", () => chooseFile(e.target.files![0]))} /></label>}
        {capabilities.camera && <button disabled={Boolean(busy)} className="button" onClick={() => void perform("Starting camera", chooseCamera)}>{busy === "Starting camera" ? "Starting camera…" : "Camera"}</button>}{capabilities.screen && <button disabled={Boolean(busy)} className="button" onClick={() => void perform("Starting share", chooseScreen)}>{busy === "Starting share" ? "Starting share…" : "Share screen"}</button>}
        {!session ? <button disabled={Boolean(busy)} className="button primary grow" onClick={() => void perform("Creating room", beginRoom)}>{busy === "Creating room" ? "Creating room…" : "Create room"}</button> : <button disabled={Boolean(busy)} className="button danger grow" onClick={() => void perform("Ending stream", endRoom)}>{busy === "Ending stream" ? "Ending stream…" : "End room"}</button>}</div>
      {!capabilities.file && !capabilities.camera && !capabilities.screen && <p className="warning">This browser does not expose a supported media-capture source. Try a current browser over HTTPS.</p>}
      {error && <p className="error">{error}</p>}
    </section>
    <aside className="dashboard">
      <div className="room-card"><small>ROOM CODE</small><strong>{session?.code ?? "— — — — — —"}</strong><p>{status}</p>{session && !persistent && <p className="warning">Local signaling mode: viewers must use this same running server. Add Upstash Redis before deploying.</p>}</div>
      <div className="panel"><div className="section-heading"><h2>Connected clients</h2><span>{peerRows.length}/2</span></div>
        {peerRows.length === 0 && <div className="empty">Share the room code. Client metrics will appear here.</div>}
        {peerRows.map((peer) => <article className="client-card" key={peer.id}><div className="row spread"><b>Client {peer.id.slice(-4).toUpperCase()}</b><span className={`status-dot ${peer.pc.connectionState}`} /> </div>
          {peer.attempt > 0 && peer.pc.connectionState !== "connected" && <p className="warning">Reconnecting: attempt {peer.attempt} of {RETRY_DELAYS_MS.length}</p>}
          <div className="metric-grid"><Metric label="Quality" value={QUALITY_LEVELS[peer.level].name} /><Metric label="ICE state" value={peer.pc.iceConnectionState} /><Metric label="Outbound" value={formatBitrate(peer.local?.outboundBitrate ?? 0)} /><Metric label="RTT" value={`${Math.round(peer.local?.rtt ?? 0)} ms`} /><Metric label="Loss" value={`${((peer.remote?.packetLoss ?? peer.local?.packetLoss ?? 0) * 100).toFixed(1)}%`} /></div>
        </article>)}
      </div>
      <div className="panel form-grid compact"><label>Controller<select value={controllerKind} onChange={(event) => setControllerKind(event.target.value as typeof controllerKind)}><option value="qtable">Q-table RL</option><option value="ppo">PPO (exported policy)</option><option value="dqn">DQN (exported policy)</option><option value="ddqn">Double DQN (exported policy)</option><option value="manual">Manual quality</option></select></label>
        {controllerKind !== "manual" && <label>QoE objective<select value={adaptationMode} onChange={(event) => setAdaptationMode(event.target.value as RewardMode)}><option value="balanced">Balanced</option><option value="quality">Quality</option><option value="stall-avoidant">Stall Avoidant</option></select></label>}
        {controllerKind === "manual" && <label>Quality level<select value={manualLevel} onChange={(event) => setManualLevel(Number(event.target.value))}>{QUALITY_LEVELS.map((level) => <option key={level.id} value={level.id}>{level.name} — {formatBitrate(level.videoBitrate)}</option>)}</select></label>}
        {controllerKind !== "manual" && <p className="mode-help">A matching {controllerKind === "ppo" ? "imported PPO policy" : controllerKind === "dqn" ? "imported DQN policy" : controllerKind === "ddqn" ? "imported Double DQN policy" : "trained Q-table"} is used when available. Otherwise the safety controller probes upward after a stable interval instead of remaining at Economy.</p>}
      </div>
      <a className="text-link" href="/train">Train or activate another policy →</a>
    </aside>
      <section className="decision panel decision-wide"><div className="section-heading"><div><small>RL DECISIONS</small><h2>Adaptation history</h2></div><span>{decisions.length ? "Newest first" : "Waiting"}</span></div>
        {decisions.length === 0 ? <div className="empty">A decision is recorded every two seconds after a viewer connects.</div> : <div className="decision-table-wrap"><table className="decision-table"><thead><tr><th>Time</th><th>Controller</th><th>Network state</th><th>Action</th><th>Q-value</th><th>Reason</th></tr></thead>
          <tbody>{decisions.map((entry) => <tr key={entry.id}><td>{entry.at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}</td><td><b>{entry.source}</b><span>{entry.controller}</span></td>
            <td><span>Path headroom {HEADROOM_LABELS[entry.state.headroom]}</span><span>Aggregate headroom {HEADROOM_LABELS[entry.state.aggregateHeadroom]}</span><span>Delivery {DELIVERY_LABELS[entry.state.delivery]}</span><span>RTT {RTT_LABELS[entry.state.rtt]} · Loss {LOSS_LABELS[entry.state.loss]}</span><span>Jitter {JITTER_LABELS[entry.state.jitter]} · Last switch {SWITCH_AGE_LABELS[entry.state.switchAge]}</span><span>Recent freeze {entry.state.freeze ? "yes" : "no"}</span><code>State key: {stateKey(entry.state)}</code></td>
            <td>{entry.transitions.map((transition) => <span key={transition.client}>C-{transition.client}: {QUALITY_LEVELS[transition.from].name} → <b>{QUALITY_LEVELS[transition.to].name}</b></span>)}</td>
            <td>{entry.qValue === undefined ? "—" : entry.qValue.toFixed(3)}</td><td>{entry.reason}</td></tr>)}</tbody></table></div>}
      </section>
  </div></main>;
}
