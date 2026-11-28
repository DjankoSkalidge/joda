import { describe, expect, test } from "vitest";
import type { InspectionState, InspectionView } from "./api/client";
import { boxRect, busyText, clampThreshold, inspectionIn, inspectionPath, mistakeText, statusParts, tagPlace } from "./inspection";

const view: InspectionView = {
  predictions: [
    { label: "cat", cx: 0.5, cy: 0.5, w: 0.2, h: 0.2, confidence: 0.8, from_tiles: false },
    { label: "cat", cx: 0.2, cy: 0.2, w: 0.1, h: 0.1, confidence: 0.4, from_tiles: true },
  ],
  ground_truth_boxes: [], ground_truth_status: "annotated", mistakes: { missed: 1, extra: 0 },
  in_test_reserve: false, error: null, notice: null,
};

function state(changes: Partial<InspectionState> = {}): InspectionState {
  return {
    id: "1", run: "001-yolo26m", folder: "/p/pool", labels: [], messages: [], has_ground_truth: true, can_tile: true,
    position: 3, total: 40, image: "c.jpg", threshold: 0.25, tiled: false, only_mistakes: false, is_marked: false,
    marked: 0, busy: null, view, problem: null, ...changes,
  };
}

describe("the status line", () => {
  test("says what the inspect window says, in its order", () => {
    expect(statusParts(state(), view)).toEqual(["3 / 40", "c.jpg", "threshold 0.25", "2 Predictions", "[annotated]"]);
  });

  test("adds tiles, Mistakes and MARKED when they are on", () => {
    const parts = statusParts(state({ tiled: true, only_mistakes: true, is_marked: true }), view);
    expect(parts.slice(3)).toEqual(["2 Predictions", "tiles on: 1 from tiles", "[annotated]", "1 missed · 0 extra", "MARKED"]);
  });

  test("leaves out what the Predictions say until they are known", () => {
    expect(statusParts(state(), null)).toEqual(["3 / 40", "c.jpg", "threshold 0.25"]);
  });
});

test("Mistakes: not judged, no Mistake at the threshold, or how many", () => {
  expect(mistakeText({ ...view, mistakes: null }, 0.25)).toBe("not judged");
  expect(mistakeText({ ...view, mistakes: { missed: 0, extra: 0 } }, 0.3)).toBe("not a Mistake at 0.30");
  expect(mistakeText(view, 0.25)).toBe("1 missed · 0 extra");
});

test("busy says what runs, and a scan where it is", () => {
  expect(busyText(state())).toBeNull();
  expect(busyText(state({ busy: { kind: "model", checking: null } }))).toBe("running the model…");
  expect(busyText(state({ busy: { kind: "tiles", checking: null } }))).toBe("running the model on tiles…");
  expect(busyText(state({ busy: { kind: "scan", checking: 7 } }))).toBe("checking 7 / 40 for Mistakes…  Esc stops");
});

test("the threshold stays within the slider's range, to two decimals", () => {
  expect(clampThreshold(0.30000000000000004, 0.05, 0.95)).toBe(0.3);
  expect(clampThreshold(1.2, 0.05, 0.95)).toBe(0.95);
  expect(clampThreshold(0, 0.05, 0.95)).toBe(0.05);
});

test("a box is placed in percentages of the image", () => {
  expect(boxRect({ label: "cat", cx: 0.5, cy: 0.5, w: 0.2, h: 0.4 })).toEqual(
    { left: "40.000%", top: "30.000%", width: "20.000%", height: "40.000%" });
});

test("a Prediction's tag goes above it and a Ground Truth Box's below, inside when there is no room", () => {
  const middle = { label: "cat", cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 };
  const atTheTop = { ...middle, cy: 0.1 };
  const atTheBottom = { ...middle, cy: 0.9 };
  expect(tagPlace(middle, false)).toBe("above");
  expect(tagPlace(atTheTop, false)).toBe("inside-top");
  expect(tagPlace(middle, true)).toBe("below");
  expect(tagPlace(atTheBottom, true)).toBe("inside-bottom");
});

test("an Inspection's address names it, so loading the page again comes back to it", () => {
  expect(inspectionPath("12")).toBe("/inspections/12");
  expect(inspectionIn(inspectionPath("12"))).toBe("12");
  expect(inspectionIn("/inspections/12/")).toBe("12");
  expect(inspectionIn("/")).toBeNull();
  expect(inspectionIn("/runs/001-yolo26m")).toBeNull();
});
