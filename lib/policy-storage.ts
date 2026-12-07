import type { DqnPolicyArtifact, MlpPolicyArtifact, PolicyArtifact, QTableArtifact } from "./types";
import { isDqnPolicy, isMlpPolicy, isQTablePolicy } from "./types";

const DB_NAME = "abr-policies";
const STORE = "policies";
const ACTIVE = "abr-active-policy";

function database(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE, { keyPath: "id" });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export async function savePolicy(policy: PolicyArtifact) {
  const db = await database();
  await new Promise<void>((resolve, reject) => {
    const request = db.transaction(STORE, "readwrite").objectStore(STORE).put(policy);
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error);
  });
  return policy;
}

export async function listPolicies(): Promise<PolicyArtifact[]> {
  const db = await database();
  return new Promise((resolve, reject) => {
    const request = db.transaction(STORE).objectStore(STORE).getAll();
    request.onsuccess = () => resolve((request.result as PolicyArtifact[])
      .filter((policy) => policy.schemaVersion === 2 || isMlpPolicy(policy) || isDqnPolicy(policy))
      .sort((a, b) => b.createdAt.localeCompare(a.createdAt)));
    request.onerror = () => reject(request.error);
  });
}

export async function deletePolicy(id: string) {
  const db = await database();
  await new Promise<void>((resolve, reject) => {
    const request = db.transaction(STORE, "readwrite").objectStore(STORE).delete(id);
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error);
  });
  if (localStorage.getItem(ACTIVE) === id) localStorage.removeItem(ACTIVE);
}

export function setActivePolicy(id: string) { localStorage.setItem(ACTIVE, id); }

export async function getPolicyForMode(viewers: 1 | 2, rewardMode: QTableArtifact["profile"]["rewardMode"]) {
  const policies = (await listPolicies()).filter(isQTablePolicy);
  const activeId = localStorage.getItem(ACTIVE);
  return policies.find((p) => p.id === activeId && p.profile.viewers === viewers && p.profile.rewardMode === rewardMode)
    ?? policies.find((p) => p.profile.viewers === viewers && p.profile.rewardMode === rewardMode);
}

async function networkPolicyForMode<T extends MlpPolicyArtifact | DqnPolicyArtifact>(
  isKind: (p: PolicyArtifact) => p is T, viewers: 1 | 2, rewardMode: QTableArtifact["profile"]["rewardMode"],
) {
  const policies = (await listPolicies()).filter(isKind);
  const activeId = localStorage.getItem(ACTIVE);
  const matches = (p: T) => p.profile.viewers.includes(viewers) && p.profile.rewardModes.includes(rewardMode);
  return policies.find((p) => p.id === activeId && matches(p)) ?? policies.find(matches);
}

export function getMlpPolicyForMode(viewers: 1 | 2, rewardMode: QTableArtifact["profile"]["rewardMode"]) {
  return networkPolicyForMode(isMlpPolicy, viewers, rewardMode);
}

export function getDqnPolicyForMode(viewers: 1 | 2, rewardMode: QTableArtifact["profile"]["rewardMode"], algorithm: DqnPolicyArtifact["algorithm"]) {
  const isAlgorithm = (p: PolicyArtifact): p is DqnPolicyArtifact => isDqnPolicy(p) && p.algorithm === algorithm;
  return networkPolicyForMode(isAlgorithm, viewers, rewardMode);
}
