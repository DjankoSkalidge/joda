import { describe, expect, it } from "vitest";
import { cropAround, MIN_SHARE } from "./region";

describe("the crop around a Box", () => {
  it("adds half the Box on every side", () => {
    const crop = cropAround({ label: "hand", cx: 0.5, cy: 0.5, w: 0.2, h: 0.1 });
    expect(crop.w).toBeCloseTo(0.4);
    expect(crop.h).toBeCloseTo(0.2);
    expect(crop.x).toBeCloseTo(0.3);
  });

  it("shows a tiny Box with what is around it", () => {
    const crop = cropAround({ label: "hand", cx: 0.5, cy: 0.5, w: 0.01, h: 0.02 });
    expect(crop.w).toBeCloseTo(MIN_SHARE);
    expect(crop.h).toBeCloseTo(MIN_SHARE);
  });

  it("stays inside the image at its edge", () => {
    const crop = cropAround({ label: "hand", cx: 0.05, cy: 0.97, w: 0.1, h: 0.06 });
    expect(crop.x).toBe(0);
    expect(crop.y + crop.h).toBeCloseTo(1);
  });

  it("is at most the whole image", () => {
    expect(cropAround({ label: "hand", cx: 0.5, cy: 0.5, w: 0.9, h: 0.9 })).toEqual({ x: 0, y: 0, w: 1, h: 1 });
  });
});
