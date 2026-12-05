import { describe, expect, it } from "vitest";
import { forward, maskedArgmax } from "./mlp";

describe("forward", () => {
  it("applies weights and bias without activation on a single output layer", () => {
    expect(forward([{ W: [[1, 2], [-3, 4]], b: [0.5, -0.5] }], [2, 3])).toEqual([8.5, 5.5]);
  });

  it("applies tanh to every layer except the last", () => {
    const out = forward([
      { W: [[1, 1], [1, -1]], b: [0, 0.5] },
      { W: [[2, 0], [0, 3]], b: [0, 0] },
      { W: [[10, 10]], b: [1] },
    ], [0.25, 0.75]);
    const first = [Math.tanh(1), Math.tanh(0)];
    const second = [Math.tanh(2 * first[0]), Math.tanh(3 * first[1])];
    expect(out).toHaveLength(1);
    expect(out[0]).toBeCloseTo(10 * second[0] + 10 * second[1] + 1, 12);
    expect(out[0]).toBeGreaterThan(1); // an activated output could not exceed 1
  });
});

describe("forward with ReLU", () => {
  it("clips negative hidden values and leaves the output layer linear", () => {
    const layers = [{ W: [[1], [-1]], b: [0, 0] }, { W: [[2, 5]], b: [-10] }];
    expect(forward(layers, [3], "relu")).toEqual([-4]); // hidden [3, 0]
    expect(forward(layers, [-3], "relu")).toEqual([5]); // hidden [0, 3]
  });
});

describe("maskedArgmax", () => {
  it("picks the largest logit when unmasked", () => {
    expect(maskedArgmax([-2, 5, 1])).toBe(1);
  });

  it("skips masked entries even when they score highest", () => {
    expect(maskedArgmax([1, 2, 9, 8], [true, true, false, false])).toBe(1);
  });

  it("handles all-negative logits and breaks ties towards the lower index", () => {
    expect(maskedArgmax([-5, -1, -3], [true, false, true])).toBe(2);
    expect(maskedArgmax([4, 4, 4], [false, true, true])).toBe(1);
  });

  it("ignores a mask that excludes everything", () => {
    expect(maskedArgmax([1, 7, 3], [false, false, false])).toBe(1);
  });
});
