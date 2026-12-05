# Flux — Adaptive P2P Bitrate Selector

Flux is a direct device-to-device streaming website with three learned adaptive controllers: tabular Q-learning (trained in the browser), and PPO and DQN (both trained offline in Python, run in the browser). One device opens **Server Mode**, chooses a local video, camera, or screen, and shares a six-character room code. Up to two devices join in **Client Mode**. Media is encrypted and sent with WebRTC; it is never uploaded to the application server.

## What is implemented

- Direct WebRTC audio/video with one host and up to two viewers.
- Per-viewer WebRTC telemetry returned over a data channel.
- Joint one/two-viewer bitrate actions applied with `RTCRtpSender.setParameters()`.
- Browser-local Q-learning in a Web Worker with Balanced, Quality, and Stall Avoidant rewards.
- Offline PPO (MaskablePPO) trained in Python, exported to JSON, and evaluated in the browser with a plain-TypeScript MLP forward pass; a safety controller takes over on unsafe jumps.
- Offline DQN and Double DQN trained in Python and run the same way as PPO, with one Q-value per joint action.
- IndexedDB policy storage plus JSON import/export.
- Expiring, token-scoped signaling rooms using Upstash Redis in production.
- In-memory signaling fallback for single-process local development.
- Responsive host, viewer, and policy-training dashboards.
- Optional TURN relay configuration.

## Local development

Requirements: Node.js 20.9 or newer and a modern browser.

```bash
npm install
npm run dev
```

Open `http://localhost:3000`. To test across physical devices, serve the development site over HTTPS or deploy it to Vercel; camera, microphone, and screen APIs require a secure context outside localhost.

Without Redis, rooms live only in the memory of one Next.js process. That is convenient locally but unsuitable for a multi-instance deployment.

## Vercel deployment

1. Create an Upstash Redis database through the Vercel Marketplace or Upstash console.
2. Configure `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` in the Vercel project. See `.env.example`. Never commit real credentials.
3. Optionally configure `TURN_URL`, `TURN_USERNAME`, and `TURN_CREDENTIAL`. Public STUN is used when TURN is absent, but restrictive NAT/firewall combinations may then fail.
4. Import the repository into Vercel and use the default Next.js build settings.

Vercel stores and forwards SDP/ICE signaling metadata only. WebRTC media does not travel through the API routes. A configured TURN server can relay encrypted packets when a direct route is unavailable, but Flux does not record or persist them.

## Demonstration

1. Open **Policies** and train one-viewer and/or two-viewer Q-tables, or import an exported PPO or DQN policy (see below). The newest compatible policy is selected automatically; **Activate** pins a preferred policy.
2. Open **Server**, select a local file, camera, or screen, and create a room.
3. Open **Client** on another device and enter the room code. Repeat for a second viewer if desired.
4. Use browser network throttling or different physical networks to observe the host dashboard change per-viewer quality every two seconds.
5. The decision panel identifies whether a Q-table entry, the PPO or DQN network, or the conservative safety fallback made the decision.

The Server dashboard's **Controller** selector switches between Q-table RL, PPO, DQN, and Manual quality; the **QoE objective** selector switches between Balanced, Quality, and Stall Avoidant. When no compatible trained policy exists, the safety controller probes upward after stable delivery instead of remaining permanently at Economy; Manual quality applies the selected level directly.

Q-table policies use reward-model schema v2. Older saved or exported tables are ignored; retrain them from the Policies page.

Ending a room displays a termination dialog to every viewer. Viewer tabs send a leave beacon during refresh/close, while heartbeat expiry releases a slot if the browser cannot deliver that beacon.

Local-file capture and screen sharing are capability-dependent. The UI reports unsupported capture rather than uploading or transcoding the file. Camera/microphone sources generally have the broadest mobile support.

## PPO training (optional, offline)

Requires Python 3.10+ (PyTorch is large; a GPU is not required, and the CPU build from download.pytorch.org is much smaller).

```bash
cd training
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python parity_test.py      # checks the Python simulator against the app's TypeScript one
python train.py            # writes model_v1.zip and model_v2.zip (1.5M steps each)
python export_policy.py    # writes policy_v1.json and policy_v2.json
cd .. && npm run compare -- --embed   # scores them and records the result inside each policy
```

Then open **Policies** in the app, click **Import**, and select `policy_v1.json` and `policy_v2.json`. On the Server page choose **Controller → PPO**.

The observation vector is defined once in `shared/obs-spec.json` and built identically by `lib/policy/spec.ts` and `training/envs/live_webrtc_env.py`. Change the spec, retrain, and re-export together. A single exported model serves all three QoE objectives via a one-hot mode input.

## DQN training (optional, offline)

Uses the same Python environment as PPO.

```bash
cd training
python dqn_test.py                          # checks the joint-action wrapper and the Double DQN target
python train_dqn.py                         # DQN and Double DQN, one and two viewers (1.5M steps each)
python export_policy.py --algo dqn ddqn     # writes dqn_v*.json, ddqn_v*.json and dqn_parity_fixture.json
cd .. && npm run compare -- --embed
```

Import `dqn_v1.json` and `dqn_v2.json` (or the `ddqn_` pair) on the **Policies** page and choose **Controller → DQN**. Both pairs run under that one controller; if both are imported, **Activate** pins one for its room size, and otherwise the newest is used. Only one policy can be pinned at a time, so to use Double DQN for both room sizes, import only the `ddqn_` files. Unlike PPO, each model serves one room size, and two viewers share one choice among 25 level pairs.

The DQN models were trained with all five levels available and mostly do worse than PPO when the source caps them (any source below 1080p). See [REPORT.md](./REPORT.md#sources-that-cap-the-levels).

## Comparing controllers

```bash
npm run compare
```

This is the standard way to compare methods. It runs fixed Medium, a rate-based rule, the safety controller, Q-learning, PPO, DQN and Double DQN through the same seeded network traces, using the same decision code as the Server page, and writes `results/comparison.md` and `results/comparison.json`.

- Scenarios: `mixed`, `broadband`, `mobile`, `unstable`; one and two viewers; all three QoE objectives. Limit with `--scenario mixed` (repeatable), `--episodes`, `--steps` or `--seed`.
- Q-tables are trained on the spot with the app's default profile. Pass `--qtable file.json` (repeatable) to evaluate exported tables.
- PPO policies default to `training/policy_v1.json` and `policy_v2.json`; override with `--ppo`.
- DQN files default to `training/dqn_v*.json` and `ddqn_v*.json` and are skipped if absent; files passed with `--dqn` replace them. Use `--only DQN` (repeatable) to run selected methods beside the safety controller.
- Compare rewards only within one objective, since each objective weights them differently.
- The **Fallback** column is the share of decisions a learned method handed to the safety controller. A high value means the row mostly measures the safety controller.

To add a method, implement `Controller` in `lib/compare/controllers.ts` and register it in `scripts/compare.ts`. Do not train or tune on the evaluation seeds (90000 and up).

## Quality levels

| Level | Video | Max resolution/FPS | Audio |
|---|---:|---:|---:|
| Economy | 250 Kbps | 360p/15 | 32 Kbps |
| Low | 600 Kbps | 480p/24 | 48 Kbps |
| Medium | 1.2 Mbps | 720p/30 | 64 Kbps |
| High | 2.5 Mbps | 1080p/30 | 96 Kbps |
| Ultra | 4.5 Mbps | 1080p/60 | 128 Kbps |

Browsers may further constrain an encoder. Flux checks source capabilities, masks unsuitable levels (except in Manual mode), and falls back to video track constraints when applying the encoding parameters fails with an error.

## Commands

```bash
npm run lint
npm test
npm run build
```

With the development server running, `npm run test:webrtc` launches Chromium pages with a synthetic camera and verifies room joining, ICE connection, and received video. Set `CHROME_PATH` if Chrome or Edge is installed in a nonstandard location.

See [PLAN.md](./PLAN.md) for the product specification and [REPORT.md](./REPORT.md) for the MDP, reward, and architectural rationale.
