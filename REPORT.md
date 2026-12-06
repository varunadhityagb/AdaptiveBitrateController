# Technical Report: Adaptive Device-to-Device Bitrate Selection

## Abstract

Flux treats WebRTC encoding selection as a sequential decision problem. Network capacity, contention, latency, loss, and decoding health evolve during a stream, while each bitrate decision affects immediate visual quality and subsequent congestion. Three learned controllers map connection state to one or two simultaneous bitrate levels: a tabular Q-learning policy trained in the browser from seeded synthetic traces, and PPO and DQN policies trained offline in Python. Runtime sessions perform inference only.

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

All learned methods train on one simulator, written in TypeScript and ported to Python; `training/parity_test.py` checks that the port gives the same observations and rewards. Capacity levels for the uplink and each downlink are drawn log-uniformly from 0.2 to 20 Mbps and held for 4 to 20 seconds, with noise, drops and spikes. Base RTT and loss vary between runs. Delivery never exceeds the target, the controller acts on the previous interval and is rewarded on the next, and every run starts at Economy. This training distribution is separate from the four evaluation scenarios.

### PPO

The PPO controller uses sb3-contrib MaskablePPO with a 128×128 tanh MLP and five logits per viewer. A separate model is trained for each room size, each for about 1.5 million steps across four environments (learning rate 3e-4, discount factor 0.9, GAE lambda 0.95, entropy coefficient 0.01). A discount of 0.99 was also trained and scored slightly lower on validation seeds. Runs last 200 steps and end as truncations, so value bootstrapping is preserved.

Unlike the Q-table, PPO consumes continuous, normalized features, including short delivery and RTT histories. The feature order and normalization constants live in `shared/obs-spec.json`, which both the Python environment and the TypeScript runtime read, and one model serves all three objectives through a one-hot mode input. The actor network is exported as plain weight matrices and evaluated in the browser without an ML runtime. At decision time the network's choice is restricted to levels the source supports, and a guard hands control to the safety controller when it proposes a jump of more than two levels during a freeze. Logit magnitudes are shown as a score in the decision table; they are not Q-values.

### DQN and Double DQN

DQN uses stable-baselines3 with a 128×128 ReLU Q-network over the same observation as PPO. One model is trained per room size. With two viewers the action is one of 25 level pairs, indexed `a * 5 + b`, as the library's DQN does not accept two separate choices. Double DQN overrides the training step so that the online network picks the next action and the target network values it. Runs end as truncations and the replay buffer keeps bootstrapping through them. All runs use 1.5 million steps in four environments, 10,000 steps before learning starts, and exploration falling from 1 to 0.05 over the first 30%. Nothing is masked in training; the browser picks the highest-valued pair the source supports and applies the same freeze guard as PPO.

The search list and selection rule were fixed before any DQN result was seen: change one setting at a time from a base (learning rate 3e-4, buffer 200,000, batch 128, discount 0.9, target update every 10,000 steps, one gradient step per four transitions), train one seed, and pick for each algorithm the highest mean reward on validation seeds (50000 and up) over all 24 cells.

| Setting | DQN | Double DQN |
|---|---:|---:|
| Base | **-0.036** | -0.053 |
| Discount 0.8 | -0.045 | **-0.029** |
| Discount 0.99 | -0.108 | -0.108 |
| Learning rate 1e-4 | -0.053 | -0.052 |
| Learning rate 5e-4 | -0.104 | -0.063 |
| Buffer 500,000 and batch 256 | -0.054 | -0.031 |
| Target update every 5,000 steps | -0.058 | -0.053 |
| One gradient step per transition | -0.096 | -0.124 |

Two more seeds (11 and 21) of each chosen setting were then trained, and the seed with the best validation score was shipped: DQN seed 1 (seeds 1, 11, 21: -0.036, -0.055, -0.050) and Double DQN seed 11 (-0.029, -0.022, -0.040). The spread between seeds is as large as many differences between settings, so the search does not rank close settings reliably.

### Differences between simulation and live use

- The simulator's capacity estimate and traces do not react to what is sent, unlike real congestion control.
- A browser's delivery ratio, RTT, jitter and frame statistics are noisier than the simulated ones.
- Source-capability masking is applied only in the browser; every level is legal in training.

The effect of these differences on real networks has not been measured.

## Evaluation

The Policies page shows each Q-table's mean reward and freeze rate over 20 fresh runs from its training distribution, using the live safety fallback. Those numbers are not comparable across profiles. Methods are compared as follows.

### Standard comparison

`npm run compare` scores every method in one TypeScript simulator that calls the browser's runtime decision code. Traces are generated before any controller runs, so methods are compared on identical conditions, and each decision is scored on the following interval. All methods use the same reward formula, and differences from the safety controller are paired by trace with 95% confidence intervals.

The simulator is still synthetic. Its traces and capacity estimate do not react to what is sent, delivered bitrate never exceeds the target, source capping is off by default, and audio is ignored. The learned methods train on this simulator under the separate training distribution, with unequal budgets of one million decisions for Q-learning and 1.5 million for PPO and DQN.

Results (100 episodes of 200 steps per cell, seeds 90000 and up, averaged over all scenarios, room sizes and objectives). The last column counts the 24 scenario, room-size and objective cells where the method was better than, worse than, or unclear against the safety controller, paired by trace at 95% confidence.

| Method | Reward | Mean level | Freeze rate | Switch rate | Fallback | Better / worse / unclear |
|---|---:|---:|---:|---:|---:|---:|
| Rate-based | -0.019 | 1.83 | 7.8% | 21.5% | n/a | 15 / 8 / 1 |
| Double DQN | -0.022 | 2.11 | 11.9% | 38.1% | 2.1% | 17 / 4 / 3 |
| DQN | -0.031 | 2.08 | 11.9% | 41.1% | 2.7% | 19 / 5 / 0 |
| Safety | -0.084 | 2.26 | 13.6% | 40.7% | n/a | baseline |
| PPO | -0.111 | 1.65 | 9.0% | 25.5% | 1.0% | 13 / 7 / 4 |
| Q-table | -0.222 | 1.41 | 11.0% | 36.9% | 11.9% | 3 / 15 / 6 |
| Fixed Medium | -0.526 | 2.00 | 22.5% | 0.5% | n/a | 0 / 23 / 1 |

| Mean reward | Rate-based | Double DQN | DQN | Safety | PPO | Q-table |
|---|---:|---:|---:|---:|---:|---:|
| `mixed` | -0.206 | -0.182 | -0.184 | -0.323 | -0.219 | -0.359 |
| `broadband` | 0.925 | 0.892 | 0.863 | 0.941 | 0.534 | 0.459 |
| `mobile` | -0.211 | -0.200 | -0.214 | -0.288 | -0.189 | -0.322 |
| `unstable` | -0.583 | -0.598 | -0.590 | -0.664 | -0.570 | -0.667 |
| Balanced objective | -0.034 | -0.041 | -0.059 | -0.094 | -0.152 | -0.221 |
| Quality objective | 0.145 | 0.265 | 0.251 | 0.190 | 0.055 | 0.068 |
| Stall avoidant objective | -0.167 | -0.289 | -0.285 | -0.347 | -0.236 | -0.514 |

Compare rewards within a row of the second table; the objectives weight them differently.

What the results show:

- Neither DQN variant beat the rate-based rule overall. Double DQN had the higher cell mean in 12 of 24 cells against it, and DQN in 10.
- Both scored above the safety controller, PPO and the Q-table on the overall average. Each had a higher cell mean than PPO in 15 of 24 cells; those counts are not paired significance tests.
- PPO was ahead of both in `mobile` (narrowly for Double DQN), `unstable` and the Stall Avoidant objective. The rate-based rule was far ahead under Stall Avoidant.
- DQN closed most of PPO's `broadband` gap but stayed below the safety controller and the rate-based rule there.
- DQN froze more often than PPO and the rate-based rule (11.9% against 9.0% and 7.8%) and switched levels much more often.

The shipped models are the best of three seeds on validation, which favours them. On the evaluation seeds, DQN seeds 1 (shipped), 11 and 21 scored -0.031, -0.052 and -0.046 (mean -0.043). Double DQN seeds 11 (shipped), 1 and 21 scored -0.022, -0.026 and -0.036 (mean -0.028). Even the weakest of these six scored above PPO, but the three-seed means are further from the rate-based rule than the shipped models are. The other seeds were scored after the selection was fixed and changed no choice.

The tuning effort was unequal. PPO had one seed and two discount values; each DQN variant had eight settings and three seeds of the chosen one. Part of DQN's advantage over PPO may come from that, and this comparison does not separate the two. Double DQN's lead over DQN is also weak evidence: the chosen settings differ in discount, the seed ranges overlap, and at some shared settings plain DQN scored higher.

#### Sources that cap the levels

The standard comparison allows all five levels, but a live source often does not: a 480p camera allows only Economy and Low, and a 720p one adds Medium. A separate check restricted every viewer to those sets, on validation seeds (50 episodes per scenario, all objectives, shipped models, nothing retuned):

| Allowed levels, viewers | Safety | Rate-based | PPO | DQN | Double DQN |
|---|---:|---:|---:|---:|---:|
| Economy–Low, 1 | -0.338 | -0.324 | -0.317 | -0.454 | -0.346 |
| Economy–Low, 2 | -0.523 | -0.480 | -0.480 | -0.571 | -0.561 |
| Economy–Medium, 1 | -0.156 | -0.127 | -0.115 | -0.262 | -0.157 |
| Economy–Medium, 2 | -0.392 | -0.325 | -0.320 | -0.378 | -0.473 |

Under these caps DQN and Double DQN mostly did worse than PPO and the rate-based rule, and often worse than the safety controller, which reverses much of their advantage above. A likely reason is that training never restricts levels, so the best Q-value among the allowed actions was never learned for that situation. A short two-viewer session on one machine with a 480p test camera was consistent with this: with ample headroom, both DQN variants mostly left one viewer at Economy, while PPO held both at Low. PPO is the safer choice for sources below 1080p.

**Training with capped sources did not fix this.** The training environment was given an option to limit the source to levels 0 to *k* in half the episodes (k drawn from 0 to 3), clamping higher requests as the browser does. DQN, Double DQN and PPO were retrained this way at the same settings, three seeds each (DQN and Double DQN 1, 11, 21; PPO 1, 2, 3), for both room sizes. The seed of each method was chosen on validation seeds with a rule written down before scoring (`results/caps/selection.md`: half the uncapped mean, half the mean over the two caps above), and the evaluation seeds (90000+) were then run once. Mean reward, 50 episodes per cell, shipped models trained without caps marked *old*:

| Evaluation seeds | Uncapped | Economy–Low | Economy–Medium | Selection score |
|---|---:|---:|---:|---:|
| Rate-based | -0.012 | -0.398 | -0.219 | -0.160 |
| PPO, cap-trained | -0.101 | -0.394 | -0.209 | -0.201 |
| PPO, old | -0.106 | -0.396 | -0.213 | -0.205 |
| Double DQN, cap-trained | -0.032 | -0.505 | -0.269 | -0.210 |
| Double DQN, old | -0.017 | -0.451 | -0.310 | -0.199 |
| Safety | -0.079 | -0.428 | -0.271 | -0.214 |
| DQN, cap-trained | -0.058 | -0.495 | -0.309 | -0.230 |
| DQN, old | -0.023 | -0.511 | -0.308 | -0.216 |

Cap-trained DQN and Double DQN scored lower than their old versions without caps. With caps the results were mixed: Double DQN was better with Economy–Medium and worse with Economy–Low, DQN was level, and both stayed below the safety controller with Economy–Low. Cap-trained PPO was level with the old PPO, which already masks disallowed levels at inference. The validation seeds gave the same picture, and the seeds varied widely (cap-trained PPO uncapped, from -0.106 to -0.235 across three seeds). A possible reason is that the model cannot see the cap in its observation, so capped and uncapped situations look alike to it; this was not tested, and doing so means adding a feature to `shared/obs-spec.json` and the browser code. The shipped models are unchanged, and the cap-trained models were not exported to the app.

Earlier Q-table results are not directly comparable: the previous table handed 86.5% of decisions to the safety controller, so its score mostly measured that controller. All results come from a synthetic simulator.

### Tests

Unit tests cover state bins, joint-action encoding, reward ordering, impairment severity, Q-table reproducibility, table lookup versus safety fallback, and manual quality application. Signaling tests cover targeted messages, the participant limit, authentication, slot reuse, signal ordering, and room ending. A separate Chromium smoke test exercises a live session. PPO runtime tests cover observation feature order, history padding, clamping, and the neutral second slot; the MLP forward pass; masked argmax; per-viewer source masking; and the safety handoff. The DQN tests cover the ReLU forward pass, joint-action decoding and masking, the safety handoff, and keeping PPO and DQN files apart. These use small hand-built policies. A further test checks that the exported DQN files give the same Q-values as PyTorch, and `training/parity_test.py` checks the Python environment against the TypeScript simulator. The exported PPO files have no such check.

### Live experiments

A suggested protocol is to train all three reward modes with the same profile and seed, then repeat the same browser-throttling schedule for each. The host dashboard shows per-viewer level, outbound bitrate, RTT, and loss, and the last 12 decisions; it does not keep totals or export a log, so longer comparisons need added instrumentation. The hypothesis is that Quality holds higher average levels, Stall Avoidant has fewer overload events, and Balanced lies between them. This has not been verified here.

## Limitations and future work

- Browser-reported bandwidth estimates and Network Information hints are not universally available.
- WebRTC has its own congestion controller, so the selected level is an upper bound rather than the exact wire bitrate.
- Local media and screen capture support differs by mobile browser.
- Synthetic training traces may not represent every real network or encoder, and the simulator greatly simplifies real congestion control.
- The safety controller moves both viewers by the same step from their own levels, based on the worst viewer's network health, so one poor path holds back or downgrades the other.
- Peer-to-peer fan-out does not scale beyond a small room; larger broadcasts should introduce an SFU.
- Future work: close the broadband gap for PPO, give the models the source cap as an observation (training with caps alone did not help), reduce its switching and freezes, tune PPO as widely as DQN before ranking them, give the two-viewer Q-state per-viewer information, train on recorded real traces, issue expiring TURN credentials, and synchronize policies across authenticated devices.
