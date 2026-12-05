export interface MlpLayer { W: number[][]; b: number[]; }

export type Activation = "tanh" | "relu";

const ACTIVATIONS: Record<Activation, (x: number) => number> = { tanh: Math.tanh, relu: (x) => Math.max(0, x) };

/**
 * Plain feed-forward pass. Every layer but the last applies the activation: tanh
 * for PPO (SB3's default for MlpExtractor), ReLU for DQN's Q-network. The last
 * layer is the raw output (logits or Q-values), left unactivated.
 */
export function forward(layers: MlpLayer[], x: number[], activation: Activation = "tanh"): number[] {
  const activate = ACTIVATIONS[activation];
  let h = x;
  layers.forEach((layer, i) => {
    const next = layer.b.map((bias, j) => {
      const row = layer.W[j];
      let sum = bias;
      for (let k = 0; k < row.length; k++) sum += row[k] * h[k];
      return sum;
    });
    h = i < layers.length - 1 ? next.map(activate) : next;
  });
  return h;
}

/** Argmax over one branch of logits, respecting a boolean mask (true = allowed). */
export function maskedArgmax(logits: number[], mask?: boolean[]): number {
  let bestIndex = -1;
  let bestValue = -Infinity;
  logits.forEach((value, index) => {
    if (mask && !mask[index]) return;
    if (value > bestValue) { bestValue = value; bestIndex = index; }
  });
  if (bestIndex === -1) return logits.indexOf(Math.max(...logits)); // mask excluded everything; ignore it
  return bestIndex;
}
