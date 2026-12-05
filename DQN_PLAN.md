# Plan: add DQN as a third learned controller

Written 5 December 2026. Status: implemented the same day. Results and deviations are in REPORT.md. One deviation: DQN files use `kind: "dqn"`, not `kind: "mlp"`.

## Where things stand

- Controllers: tabular Q-learning (trained in the browser), PPO (trained in Python), a safety controller, and manual quality.
- Standard comparison: `npm run compare` (see README). Results go to `results/`, which Git ignores.
- Both learned methods train on one simulator: `lib/compare/` in TypeScript, ported to `training/network_sim.py`. `training/parity_test.py` checks the port.
- Python packages are installed in `training/.venv` (CPU torch, stable-baselines3 2.9.2, sb3-contrib).
- Git: `main` tracks the `fork` remote (varunadhityagb/AdaptiveBitrateController) at `ca360e6`. `origin` is the original repo. Pushing to the fork's `main` should redeploy https://adaptive-bitrate-controller.vercel.app.
- Left uncommitted on purpose: `.gitignore` (Vercel CLI additions), `next.config.ts` (local dev origin), `bun.lock`. This plan file is uncommitted too.

Baseline to beat (evaluation seeds 90000+, average of 24 cells):

| Method | Reward | Mean level | Freeze rate |
|---|---:|---:|---:|
| Rate-based | -0.019 | 1.83 | 7.8% |
| Safety | -0.084 | 2.26 | 13.6% |
| PPO | -0.111 | 1.65 | 9.0% |
| Q-table | -0.222 | 1.41 | 11.0% |
| Fixed Medium | -0.526 | 2.00 | 22.5% |

PPO's main weakness is `broadband` (0.534 against Safety's 0.941), where it picks levels that are too low.

## Design

| Topic | Proposal | Reason |
|---|---|---|
| Library | `stable_baselines3.DQN` | Already installed |
| Variant | Plain DQN first, Double DQN second | The library's DQN is not Double or Dueling; Double needs a small `train()` override |
| Observation | Same 38 features (`shared/obs-spec.json`) | Fair against PPO, no spec change |
| Actions | `Discrete(5)` for one viewer, `Discrete(25)` for two, index `a * 5 + b` | The library's DQN does not accept `MultiDiscrete`; same encoding as `encodeAction` |
| Models | One per viewer count, all three objectives via the mode one-hot | Same as PPO |
| Network | Start at 128×128 with ReLU | Comparable size to PPO |
| Training budget | 1.5 million steps first | Same as PPO |
| Training data | Existing training distribution | Never train or tune on evaluation seeds |
| Masking | None in training; at inference take the best joint action whose levels are all allowed | Matches how the simulator treats PPO |
| Safety guard | Reuse `isUnsafeJump` and `safetyDecision` | Same protection as PPO |

Starting hyperparameters (to tune): learning rate 1e-4 to 5e-4, replay buffer 200k to 500k, batch 128 or 256, discount 0.8 to 0.99, target update every 5k to 10k steps, final exploration 0.05 over the first 30% of training.

## Steps

1. **Training** — `training/train_dqn.py`: wrap `LiveWebRTCEnv` so two viewers expose `Discrete(25)`. Save `model_dqn_v1.zip` and `model_dqn_v2.zip`.
2. **Export** — extend `training/export_policy.py`. Layers are at `policy.q_net.q_net` (Linear, ReLU, Linear, ReLU, Linear). Write `dqn_v1.json` and `dqn_v2.json` with new fields `algorithm: "dqn"` and `activation: "relu"`.
3. **Runtime** — `lib/policy/mlp.ts` only does tanh: add ReLU, with tanh as the default. Add `lib/policy/dqn.ts` with a `decideDqn` beside `decidePpo`.
4. **Keep PPO and DQN apart** — both are `kind: "mlp"`. Without a filter, `getMlpPolicyForMode` in `lib/policy-storage.ts` could hand a DQN file to PPO. Treat a missing `algorithm` as `ppo` so existing files still work.
5. **Interface** — `app/host/page.tsx` (controller option, decision source, reason text), `lib/policy/qtable.ts` (`Decision.source`), `app/train/page.tsx` (card label, import check), `lib/types.ts`.
6. **Comparison** — add `dqnController` in `lib/compare/controllers.ts`; in `scripts/compare.ts` add a `--dqn` option and make `--embed` cover DQN files.
7. **Tests** — ReLU forward pass, joint-action decoding and masking, safety handoff, PPO/DQN policy selection. Add a check that exported weights give the same Q-values in Python and TypeScript.
8. **Tune** on validation seeds only (`npm run compare -- --seed 50000 --out results/val`), pick one setting, then run the evaluation seeds once.
9. **Docs** — README, PLAN.md and REPORT.md, including results that are worse than expected.

## Done when

- DQN appears in `npm run compare` with paired results against Safety.
- It can be imported and selected on the Server page.
- `npm test`, `npm run lint`, `npx tsc --noEmit`, `npm run build`, `python parity_test.py` and `npm run test:webrtc` pass.
- The report states how DQN compares with PPO, Q-table, Safety and Rate-based. Beating them is a goal, not a requirement.

## Risks

- 25 joint actions learn more slowly than PPO's two sets of 5.
- Plain DQN tends to overestimate values; compare with Double DQN before drawing conclusions.
- One training seed is weak evidence. Train at least three if time allows.
- The simulator is synthetic and its capacity estimate does not react to what is sent.

## Local environment notes

- The local `.env` points to a Redis host that did not resolve. For the smoke test, start the dev server with `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` set to empty.
- PPO training ran at about 1750 steps per second with four environments. Off-policy DQN speed has not been measured.

## Open questions

1. Plain DQN only, or Double DQN as a separate entry in the comparison?
2. Should LinUCB follow as the fourth method?
