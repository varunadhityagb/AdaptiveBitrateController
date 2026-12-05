import { afterEach, describe, expect, it, vi } from "vitest";
import { getDqnPolicyForMode, getMlpPolicyForMode } from "./policy-storage";
import type { PolicyArtifact } from "./types";

const profile = { name: "p", rewardModes: ["balanced"], viewers: [1] };
const artifact = (id: string, kind: "mlp" | "dqn", createdAt: string) =>
  ({ schemaVersion: 3, kind, id, createdAt, profile }) as unknown as PolicyArtifact;

/** The little of IndexedDB that listPolicies uses. */
function stubStore(policies: PolicyArtifact[]) {
  const succeed = <T extends object>(request: T) => { queueMicrotask(() => (request as { onsuccess?: () => void }).onsuccess?.()); return request; };
  const db = { transaction: () => ({ objectStore: () => ({ getAll: () => succeed({ result: [...policies] }) }) }) };
  vi.stubGlobal("indexedDB", { open: () => succeed({ result: db }) });
}

afterEach(() => { vi.unstubAllGlobals(); localStorage.clear(); });

describe("network policy selection", () => {
  const ppo = artifact("ppo", "mlp", "2026-01-01");
  const dqn = artifact("dqn", "dqn", "2026-02-01");
  const older = artifact("older-dqn", "dqn", "2026-01-15");

  it("never hands a DQN file to PPO or the reverse, even when the other is newer or active", async () => {
    stubStore([ppo, dqn]);
    localStorage.setItem("abr-active-policy", "dqn");
    expect((await getMlpPolicyForMode(1, "balanced"))?.id).toBe("ppo");
    localStorage.setItem("abr-active-policy", "ppo");
    expect((await getDqnPolicyForMode(1, "balanced"))?.id).toBe("dqn");
  });

  it("prefers the activated DQN file over a newer one", async () => {
    stubStore([older, dqn]);
    expect((await getDqnPolicyForMode(1, "balanced"))?.id).toBe("dqn");
    localStorage.setItem("abr-active-policy", "older-dqn");
    expect((await getDqnPolicyForMode(1, "balanced"))?.id).toBe("older-dqn");
  });

  it("returns nothing for a room size no file serves", async () => {
    stubStore([dqn]);
    expect(await getDqnPolicyForMode(2, "balanced")).toBeUndefined();
  });
});
