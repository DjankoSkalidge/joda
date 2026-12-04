import { describe, expect, it } from "vitest";
import { boxAt, boxFromDrag, boxOnScreen, clampView, cornerAt, fit, isZoomed, move, MAX_ZOOM, pinch, plainBox, resize, sameBox, toImage, zoomAt } from "./view";

const image = { w: 400, h: 200 };
const stage = { w: 1000, h: 1000 };

describe("fitting and zooming", () => {
  it("fits the whole image, centred", () => {
    expect(fit(image, stage)).toEqual({ s: 2.5, x: 0, y: 250 });
  });

  it("zooms around the point under the fingers, which stays where it is", () => {
    const view = zoomAt(fit(image, stage), image, stage, 2, { x: 500, y: 500 });
    expect(view.s).toBe(5);
    expect(toImage(view, image, { x: 500, y: 500 })).toEqual({ x: 0.5, y: 0.5 });
    expect(isZoomed(view, image, stage)).toBe(true);
  });

  it("never zooms out past fitting, nor in past MAX_ZOOM", () => {
    const start = fit(image, stage);
    expect(zoomAt(start, image, stage, 0.2, { x: 0, y: 0 })).toEqual(start);
    expect(zoomAt(start, image, stage, 100, { x: 500, y: 500 }).s).toBe(2.5 * MAX_ZOOM);
  });

  it("keeps a zoomed image covering the stage", () => {
    const view = clampView({ s: 10, x: 300, y: -5000 }, image, stage);
    expect(view.x).toBe(0);
    expect(view.y).toBe(1000 - 2000);
  });

  it("pinches: spreading the fingers to twice as far zooms in twice", () => {
    const start = fit(image, stage);
    const view = pinch(start, image, stage, { x: 400, y: 500 }, { x: 600, y: 500 }, { x: 300, y: 500 }, { x: 700, y: 500 });
    expect(view.s).toBe(5);
    expect(toImage(view, image, { x: 500, y: 500 })).toEqual({ x: 0.5, y: 0.5 });
  });
});

describe("Boxes on screen", () => {
  const view = fit(image, stage); // the image from (0, 250) to (1000, 750)

  it("draws a Box from a drag in any direction, clamped to the image", () => {
    expect(boxFromDrag(view, image, "cat", { x: 500, y: 500 }, { x: 250, y: 100 })).toEqual({
      label: "cat", cx: 0.375, cy: 0.25, w: 0.25, h: 0.5,
    });
  });

  it("takes a drag too small for a Box as a tap", () => {
    expect(boxFromDrag(view, image, "cat", { x: 500, y: 500 }, { x: 502, y: 520 })).toBeNull();
  });

  it("puts a Box back where it was drawn", () => {
    expect(boxOnScreen(view, image, { label: "cat", cx: 0.5, cy: 0.5, w: 0.2, h: 0.4 })).toEqual({ x0: 400, y0: 400, x1: 600, y1: 600 });
  });

  it("finds the topmost Box under a point", () => {
    const boxes = [
      { label: "cat", cx: 0.5, cy: 0.5, w: 0.8, h: 0.8 },
      { label: "dog", cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 },
    ];
    expect(boxAt(boxes, { x: 0.5, y: 0.5 })).toBe(1);
    expect(boxAt(boxes, { x: 0.2, y: 0.2 })).toBe(0);
    expect(boxAt(boxes, { x: 0.01, y: 0.01 })).toBe(-1);
  });

  it("finds the corner within reach, the nearest one", () => {
    const rect = { x0: 100, y0: 100, x1: 130, y1: 130 };
    expect(cornerAt(rect, { x: 128, y: 125 }, 20)).toBe("se");
    expect(cornerAt(rect, { x: 300, y: 300 }, 20)).toBeNull();
  });

  it("resizes from a corner, keeping the opposite one, even past it", () => {
    const box = { label: "cat", cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 };
    expect(resize(box, "se", { x: 0.8, y: 0.9 })).toEqual({ label: "cat", cx: 0.6, cy: 0.65, w: 0.4, h: 0.5 });
    expect(resize(box, "nw", { x: 0.7, y: 0.7 })).toEqual({ label: "cat", cx: 0.65, cy: 0.65, w: 0.1, h: 0.1 });
  });

  it("moves a Box and keeps it on the image whole", () => {
    expect(move({ label: "cat", cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }, 0.6, -0.1)).toEqual({ label: "cat", cx: 0.9, cy: 0.4, w: 0.2, h: 0.2 });
  });
});

describe("a Box's values (ADR 0050)", () => {
  const hand = { label: "hand", cx: 0.5, cy: 0.5, w: 0.2, h: 0.2, values: { orientation: "left" } };

  it("are kept when the Box is moved or resized, and sent back", () => {
    expect(move(hand, 0.1, 0).values).toEqual({ orientation: "left" });
    expect(resize(hand, "se", { x: 0.7, y: 0.7 }).values).toEqual({ orientation: "left" });
    expect(plainBox(hand).values).toEqual({ orientation: "left" });
  });
});

describe("Suggestions (ADR 0045)", () => {
  const suggestion = { label: "cat", cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 };

  it("sends a Suggestion back as a plain Box", () => {
    expect(plainBox({ ...suggestion, suggested: true } as typeof suggestion)).toEqual({ ...suggestion, values: {} });
  });

  it("is no longer one once moved, resized or given another Label", () => {
    expect(sameBox(suggestion, { ...suggestion })).toBe(true);
    expect(sameBox(suggestion, move(suggestion, 0.1, 0))).toBe(false);
    expect(sameBox(suggestion, { ...suggestion, label: "dog" })).toBe(false);
  });
});
