# Direct Adaptive Streaming with Learned Bitrate Control

## Summary

Flux is a browser-based, device-to-device streaming site. Streaming needs no Docker, media upload, Python service, FFmpeg, or HLS server. Python is used only for optional offline PPO and DQN training.

The website has two roles:

- **Server Mode:** selects a local file, camera/microphone, or screen source and broadcasts it.
- **Client Mode:** joins a room and watches the live stream.

The site is designed for Vercel. WebRTC carries media from the server device to as many as two client devices. API routes and Redis handle only temporary connection signaling.

This document describes what the code currently does. Work that was planned but is not built is listed under [Not yet implemented](#not-yet-implemented).

## Architecture and product behavior

### Web application

- Next.js, React, and TypeScript, with responsive layouts.
- A landing page links to Server Mode, Client Mode, and the Policies page.
- Capture sources the browser does not expose are hidden. A warning appears when none is available.
- Sources:
  - Local video-file playback, captured with `captureStream()` or `mozCaptureStream()`.
  - Camera and microphone through `getUserMedia()`.
  - Screen and optional system audio through `getDisplayMedia()`.
- Local files get the browser's native playback controls. Changing the source during a session renegotiates every client connection.
- When a source track ends on its own (screen sharing stopped from the browser, a device removed, a file finishing), the server shows it and sends clients a `source-state` signal. The room stays open, adaptation pauses without live video, and choosing a new source (or replaying the file) resumes the stream.
- Clients receive the live stream only.
- Each client has its own `RTCPeerConnection` and its own encoding settings.

### Rooms, signaling, and connectivity

- Six-character room codes. A valid code joins immediately without server approval.
- Vercel HTTP API routes carry SDP offers, answers, and ICE candidates. Clients and server poll about every 700 ms.
- Signaling records live in Upstash Redis, or in process memory when Redis is not configured:
  - Room and signal TTL of two hours, refreshed by activity in Redis.
  - Maximum two client slots. A client that stops polling for 20 seconds loses its slot at the next join attempt.
  - The signal log keeps the latest 500 messages per room.
  - The server receives a private host token; each client receives its own participant token.
- Per-IP rate limits per minute: 10 room creations, 20 join attempts, 600 signal writes. Signal reads, room deletion, and leaving are not rate limited.
- Ending a room notifies clients, rejects new joins, and shortens the room record's TTL to five minutes. The signal log expires on its own TTL.
- A client sends a leave beacon when its page is hidden. 
- The server rebuilds a peer connection that fails, stays disconnected for eight seconds, or does not connect within 15 seconds of an offer. After six attempts with growing delays it drops the peer; the client can ask again with **Retry now**. A client that has lost its slot or room is told and offered a rejoin.
- SDP and ICE messages carry a connection ID so that leftovers from a replaced connection are ignored.
- Public Google STUN servers by default.
- Optional TURN through environment variables. TURN may relay encrypted packets when a direct path is impossible.
- No media bytes, selected files, Q-tables, or session recordings pass through the API routes or Redis.

### WebRTC bitrate actions

Five joint audio/video levels:

| Level | Video target | Maximum output | Frame rate | Audio target |
|---|---:|---:|---:|---:|
| Economy | 250 Kbps | 360p | 15 fps | 32 Kbps |
| Low | 600 Kbps | 480p | 24 fps | 48 Kbps |
| Medium | 1.2 Mbps | 720p | 30 fps | 64 Kbps |
| High | 2.5 Mbps | 1080p | 30 fps | 96 Kbps |
| Ultra | 4.5 Mbps | 1080p | 60 fps | 128 Kbps |

- Decisions are applied with `RTCRtpSender.setParameters()` using `maxBitrate`, `maxFramerate`, `scaleResolutionDownBy`, and `degradationPreference`.
- If `setParameters()` throws for video, track constraints are applied instead. If it throws for audio, the browser keeps control of audio.
- Levels above the source resolution or frame rate are masked (levels up to 30 fps are always allowed on frame rate). Manual mode skips this mask.

## Controllers

The server chooses one of four controllers: **Q-table**, **PPO**, **DQN**, or **Manual** (one fixed level for all clients). A rule-based **safety controller** backs up the learned ones. Active policies are never updated during a stream.

### Telemetry

An adaptation cycle runs every two seconds. The server combines its own WebRTC statistics with statistics each client sends over an ordered data channel:

- Outbound and inbound video bitrate.
- Estimated available outgoing bitrate, when exposed.
- Round-trip time, packet loss, and jitter.
- Dropped and decoded frames, freeze count and duration, and jitter-buffer delay, combined into an impairment severity from 0 to 1.
- Quality-limitation reason, when exposed.
- Optional `navigator.connection` type, downlink estimate, and RTT.

### Q-table state

| Feature | Definition | Bin edges |
|---|---|---|
| Headroom | Lowest ratio of estimated capacity to current video target across clients | 0.75, 1, 1.5, 2.5 |
| Delivery | Lowest inbound/outbound ratio | 0.5, 0.75, 0.9, 1.1 |
| RTT | Highest across clients, ms | 75, 150, 300 |
| Loss | Highest across clients | 0.01, 0.03, 0.08 |
| Jitter | Highest across clients, seconds | 0.03, 0.075 |
| Freeze | Any impairment severity of 0.25 or more | yes/no |
| Current levels | One per client | five each |
| Time since switch | Most recent change on any client, seconds | 4, 10 |
| Aggregate headroom | Total estimated capacity over total target | 0.75, 1, 1.5, 2.5 |

Estimated capacity is the lower of the available outgoing bitrate and the downlink hint. When neither exists, it equals the current target. A missing delivery measurement counts as 100%. Connection type is collected but is not part of the state.

### Q-learning

- Sparse tabular Q-tables, trained in a Web Worker on the same simulator and decision cycle as the standard comparison.
- Separate one-client and two-client tables. Two clients use a joint action with 25 level pairs.
- Discount factor `0.8`. The step size for a state-action pair starts at `1` and shrinks as `1 / (1 + tries)^0.7`, down to `0.01`.
- Epsilon starts at `1.0` and falls linearly to `0.05`, reaching the floor at about 76% of training.
- Default one million training steps, grouped into 200-step runs over fresh network conditions.
- Configurable seed; the same profile and seed give the same table and evaluation.
- The profile sets the bandwidth range, volatility, base latency, base loss, viewer count, and reward mode. The uplink and each downlink vary independently; RTT and loss vary between runs.
- States seen fewer than 20 times are left out of the table.
- Policies are stored in IndexedDB, with JSON import and export.
- A missing state goes to the safety controller. Actions never tried in a state are not chosen.

### PPO

- MaskablePPO (sb3-contrib) trained offline in Python, one model per room size, each serving all three reward modes. The training simulator is a checked port of the TypeScript one.
- Observation order and normalization are defined in `shared/obs-spec.json`.
- Exported as JSON weight matrices and evaluated in TypeScript.
- A proposed jump of more than two levels during a freeze goes to the safety controller.

### DQN

- DQN and Double DQN (stable-baselines3) trained offline in Python on the PPO environment, one model per room size, each serving all three reward modes. Both run under the **DQN** controller.
- Same observation as PPO. The network is 128×128 with ReLU and has one output per action: 5 for one viewer, or 25 level pairs for two.
- No actions are masked in training. In the browser the highest-valued action whose levels the source supports for every viewer is chosen.
- Exported files use `kind: "dqn"`, so builds without DQN support reject them instead of reading them as PPO.
- A proposed jump of more than two levels during a freeze goes to the safety controller.

### Safety controller

Network health is judged from the worst client, and each client moves from its own current level. It steps down one level (two in Stall Avoidant) on a freeze, headroom below 0.75, delivery below 50%, or loss of at least 8%. Otherwise it probes upward when delivery and loss are healthy, with timing that depends on the reward mode, and adds a further step when headroom is at least 1.5.

### Reward

`quality − impairment penalty − switching penalty − underutilization penalty`

| Mode | Quality | Freeze | Switching | Underutilization |
|---|---:|---:|---:|---:|
| Balanced | 1.45 | 3.5 | 0.35 | 0.65 |
| Quality | 1.9 | 2.8 | 0.2 | 0.85 |
| Stall avoidant | 1.1 | 4.75 | 0.4 | 0.35 |

- Quality is the mean selected level divided by 4, so clients count equally.
- The impairment penalty uses the larger of measured impairment and overload severity. Overload severity starts when total requested video bitrate exceeds capacity by 5% and saturates at 50%.
- Switching is the mean level change divided by 4.
- Underutilization is the unused fraction of capacity.
- Latency has no direct reward term.

## Interfaces

- Server dashboard:
  - Source preview, room code, and connected clients.
  - Per client: quality level, ICE state, outbound bitrate, RTT, and loss.
  - Controller, reward-mode, and manual-level selectors.
  - History of the last 12 decisions: controller, state bins and key, level changes, Q-value (Q-table and DQN) or PPO logit score, and a reason that notes source capping.
- Client dashboard:
  - Live player with native controls.
  - Connection status, quality level, inbound bitrate, RTT, loss, jitter, dropped frames, and network type.
  - A dialog when the server ends the stream, and one with a rejoin button when the client is no longer in the room.
  - Notices for a stopped source and for an interrupted connection (with **Retry now**).
- Policies page:
  - Network-profile editor, reward mode, and viewer count.
  - Training progress and cancellation.
  - Per policy: mean reward, freeze rate, and state count (layer count for PPO and DQN).
  - Activation, deletion, import, and export. One policy is pinned at a time; otherwise the newest compatible one is used.
- Signaling API:
  - `POST /api/rooms`
  - `POST /api/rooms/:code/join`
  - `POST /api/rooms/:code/signals`
  - `GET /api/rooms/:code/signals?cursor=...`
  - `POST /api/rooms/:code/leave`
  - `DELETE /api/rooms/:code`
  - `GET /api/ice-config`
- TypeScript types live in `lib/types.ts`. Policy artifacts are versioned: schema 2 for Q-tables, schema 3 for PPO (`kind: "mlp"`) and DQN (`kind: "dqn"`).

## Comparing controllers

`npm run compare` evaluates all controllers and two baselines on shared seeded traces with common metrics. See [README.md](./README.md#comparing-controllers).

## Testing

Current coverage:

- Unit tests: state discretization, joint-action encoding, reward ordering, impairment severity, seeded Q-training reproducibility, table lookup and safety fallback, and manual quality application.
- Recovery tests: source-track state and listeners, and reconnection timing, retry limit, and cancellation.
- PPO runtime tests: observation feature order, history padding, clamping and neutral second slot, MLP forward pass, masked argmax, per-viewer source masking, and the safety handoff.
- DQN tests: ReLU forward pass, joint-action decoding and masking, safety handoff, PPO/DQN policy selection, and that the exported DQN files give PyTorch's Q-values. `training/dqn_test.py` checks the joint-action wrapper and the Double DQN target.
- Signaling tests (in-memory store): targeted delivery, two-client limit, token checks, slot reuse, signal ordering, and room ending.
- `npm run test:webrtc` (needs a running server and Chromium): joining, received video, decision history, quality increase, manual override, second client, reload and rejoin, and room ending.

## Not yet implemented

- Interface: server playback controls beyond the native ones for files; per-client jitter, frame health, and QoE; aggregate upload and encoding load; Q-values for masked actions and per-action mask reasons; client freeze count; held-out evaluation detail (mean level, switch rate, underutilization are computed for Q-tables but not shown).
- Verification of encoder parameters after applying them, a record of unsupported controls in the interface, and masking by encoder or device capability.
- Connection-type hints in the Q-state, a latency reward term, and device encoding limits in synthetic training.
- Starter profiles for constrained mobile and unstable wireless networks (only a wide-range default exists).
- Versioned signaling envelopes and telemetry.
- Tests for the exported PPO models, epsilon decay, switching and underutilization behavior, Redis behavior, TTLs, room-code collisions, rate limits, source replacement, two-client contention, and mobile layouts.

## Acceptance criteria

- One server can stream to two clients without uploading the source media.
- Each client can receive a different bitrate under a learned two-client policy.
- Every adaptation is labelled with its controller and state.
- The stream remains functional when optional network-information fields are absent.
- Identical seeds reproduce Q-training results.
- The project runs with `npm install` and `npm run dev` and deploys through a standard Vercel build.

## Assumptions and deferred questions

- No Docker, native companion application, FastAPI, FFmpeg, HLS packaging, media uploads, authentication accounts, recording, or online learning.
- Server Mode refers to the broadcasting browser, not a media backend.
- Exact ISP bandwidth cannot be read reliably from a browser; WebRTC statistics and optional connection hints are the controller inputs.
- Source availability depends on the browser. `captureStream()` and screen capture are not universally available ([MDN media capture](https://developer.mozilla.org/en-US/docs/Web/API/HTMLMediaElement/captureStream), [MDN screen capture](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getDisplayMedia)).
- Dynamic encoding parameters vary across browsers ([MDN `setParameters`](https://developer.mozilla.org/en-US/docs/Web/API/RTCRtpSender/setParameters)).

Questions for a later version:

1. Should policies and session metrics sync across devices through user accounts?
2. Should clients be able to request playback controls or communicate with the server?
3. Should a later version add encrypted recording or replay?
4. Should scaling beyond two clients use a dedicated SFU rather than direct peer connections?
