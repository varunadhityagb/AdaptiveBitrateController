# Technical Report: Adaptive Device-to-Device Bitrate Selection

## Abstract

Flux treats WebRTC encoding selection as a sequential decision problem. Network capacity, contention, latency, loss, and decoding health evolve during a stream, while each bitrate decision affects immediate visual quality and subsequent congestion. Two learned controllers map connection state to one or two simultaneous bitrate levels: a tabular Q-learning policy trained in the browser from seeded synthetic traces, and a PPO policy trained offline in Python. Runtime sessions perform inference only.

## Architecture and privacy

The application has Server and Client modes. Short-lived API requests exchange SDP and ICE metadata through Redis, or through process memory when Redis is not configured. Each viewer then establishes a separate encrypted WebRTC peer connection with the server browser. Receiver statistics return over the connection's data channel. No media is sent to Redis or Vercel, and policies remain in browser IndexedDB unless explicitly exported.

Separate peer connections make per-viewer bitrate control possible, at the cost of encoding and uploading one stream per viewer. Version one therefore caps a room at two viewers. TURN is optional for networks on which NAT traversal cannot form a direct path.

## Markov decision process

Every two seconds the Q-table controller represents the environment by bins for available-to-target bandwidth ratio, delivered-to-sent ratio, round-trip time, packet loss, jitter, recent freezes, current levels, time since the last switch, and aggregate headroom. With two viewers, the network features take the worse of the two. When the browser gives no capacity estimate, capacity is assumed equal to the current target; measured RTP byte deltas, packet health, and frame health carry the remaining signal.

There are five joint audio/video levels. A one-viewer table has five actions. A two-viewer table has 25 ordered action pairs, allowing the controller to reason about aggregate upload contention rather than running independent agents.

The reward is:

`quality reward - impairment penalty - switching penalty - underutilization penalty`

The quality term rewards higher levels and the underutilization term penalizes unused capacity, so both discourage remaining low when the path can sustain more. The switching term discourages oscillation and large jumps. Impairment is proportional rather than binary: a few isolated dropped frames are tolerated, while concentrated frame loss, long freezes, jitter-buffer delay, and capacity overload receive progressively larger penalties. Three weight sets expose Balanced, Quality, and Stall Avoidant objectives (values in [PLAN.md](./PLAN.md#reward)). The TypeScript trainer and the Python PPO environment use the same weights, reward formula and impairment estimate.

## Learning and deployment

### Tabular Q-learning

Training uses epsilon-greedy tabular Q-learning with discount factor 0.8, a per-pair step size that decays from 1 to 0.01, and epsilon falling linearly from 1.0 to 0.05, over one million decisions by default. Each 200-decision run draws new network conditions from the training distribution described below. The decay and discount were chosen on validation seeds; with the earlier constant step size of 0.1, results were lower and varied widely between settings. Tables are sparse maps keyed by the discretized state. States visited fewer than 20 times are dropped.

An unseen live state invokes the rule-based safety controller and is visibly labelled as such. Actions never tried in a known state are not chosen, so an untried zero cannot beat a tried action with a negative value. Live inference never mutates an active policy.

### Training simulator

Both learned methods train on one simulator, written in TypeScript and ported to Python; `training/parity_test.py` checks that the port gives the same observations and rewards. Capacity levels for the uplink and each downlink are drawn log-uniformly from 0.2 to 20 Mbps and held for 4 to 20 seconds, with noise, drops and spikes. Base RTT and loss vary between runs. Delivery never exceeds the target, the controller acts on the previous interval and is rewarded on the next, and every run starts at Economy. This training distribution is separate from the four evaluation scenarios.

### PPO

The PPO controller uses sb3-contrib MaskablePPO with a 128×128 tanh MLP and five logits per viewer. A separate model is trained for each room size, each for about 1.5 million steps across four environments (learning rate 3e-4, discount factor 0.9, GAE lambda 0.95, entropy coefficient 0.01). A discount of 0.99 was also trained and scored slightly lower on validation seeds. Runs last 200 steps and end as truncations, so value bootstrapping is preserved.

Unlike the Q-table, PPO consumes continuous, normalized features, including short delivery and RTT histories. The feature order and normalization constants live in `shared/obs-spec.json`, which both the Python environment and the TypeScript runtime read, and one model serves all three objectives through a one-hot mode input. The actor network is exported as plain weight matrices and evaluated in the browser without an ML runtime. At decision time the network's choice is restricted to levels the source supports, and a guard hands control to the safety controller when it proposes a jump of more than two levels during a freeze. Logit magnitudes are shown as a score in the decision table; they are not Q-values.

### Differences between simulation and live use

- The simulator's capacity estimate and traces do not react to what is sent, unlike real congestion control.
- A browser's delivery ratio, RTT, jitter and frame statistics are noisier than the simulated ones.
- Source-capability masking is applied only in the browser; every level is legal in training.

The effect of these differences on real networks has not been measured.

## Evaluation

The Policies page shows each Q-table's mean reward and freeze rate over 20 fresh runs from its training distribution, using the live safety fallback. Those numbers are not comparable across profiles. Methods are compared as follows.

### Standard comparison

`npm run compare` scores every method in one TypeScript simulator that calls the browser's runtime decision code. Traces are generated before any controller runs, so methods are compared on identical conditions, and each decision is scored on the following interval. All methods use the same reward formula, and differences from the safety controller are paired by trace with 95% confidence intervals.

The simulator is still synthetic. Its traces and capacity estimate do not react to what is sent, delivered bitrate never exceeds the target, source capping is off by default, and audio is ignored. Q-learning and PPO train on this simulator under the separate training distribution, with unequal budgets of one million and 1.5 million decisions.

Results after retraining (100 episodes of 200 steps per cell, seeds 90000 and up, averaged over all scenarios, room sizes and objectives):

| Method | Reward | Mean level | Freeze rate | Fallback |
|---|---:|---:|---:|---:|
| Rate-based | -0.019 | 1.83 | 7.8% | n/a |
| Safety | -0.084 | 2.26 | 13.6% | n/a |
| PPO | -0.111 | 1.65 | 9.0% | 1.0% |
| Q-table | -0.222 | 1.41 | 11.0% | 11.9% |
| Fixed Medium | -0.526 | 2.00 | 22.5% | n/a |

Across the 24 scenario, room-size and objective cells, paired against the safety controller at 95% confidence, PPO was better in 13, worse in 7 and unclear in 4. It scored higher in `mixed`, `mobile` and `unstable` but much lower in `broadband` (0.534 against 0.941), where it chose lower levels than the path could carry, and so ranked below the safety controller on the overall average. The Q-table was better in 3 cells, worse in 15 and unclear in 6. The rate-based rule had the highest overall average.

Earlier results are not directly comparable for the learned methods as policies: the previous Q-table handed 86.5% of decisions to the safety controller, so its score mostly measured that controller. The comparison uses one training seed per method and a few hyperparameter settings, so other configurations may do better.

### Tests

Unit tests cover state bins, joint-action encoding, reward ordering, impairment severity, Q-table reproducibility, table lookup versus safety fallback, and manual quality application. Signaling tests cover targeted messages, the participant limit, authentication, slot reuse, signal ordering, and room ending. A separate Chromium smoke test exercises a live session. PPO runtime tests cover observation feature order, history padding, clamping, and the neutral second slot; the MLP forward pass; masked argmax; per-viewer source masking; and the safety handoff. They use small hand-built policies, so they do not check the exported models or parity with the Python training environment.

### Live experiments

A suggested protocol is to train all three reward modes with the same profile and seed, then repeat the same browser-throttling schedule for each. The host dashboard shows per-viewer level, outbound bitrate, RTT, and loss, and the last 12 decisions; it does not keep totals or export a log, so longer comparisons need added instrumentation. The hypothesis is that Quality holds higher average levels, Stall Avoidant has fewer overload events, and Balanced lies between them. This has not been verified here.

## Limitations and future work

- Browser-reported bandwidth estimates and Network Information hints are not universally available.
- WebRTC has its own congestion controller, so the selected level is an upper bound rather than the exact wire bitrate.
- Local media and screen capture support differs by mobile browser.
- Synthetic training traces may not represent every real network or encoder, and the simulator greatly simplifies real congestion control.
- The safety controller moves both viewers by the same step from their own levels, based on the worst viewer's network health, so one poor path holds back or downgrades the other.
- Peer-to-peer fan-out does not scale beyond a small room; larger broadcasts should introduce an SFU.
- Future work: close the broadband gap for PPO, give the two-viewer Q-state per-viewer information, train on recorded real traces, issue expiring TURN credentials, and synchronize policies across authenticated devices.
