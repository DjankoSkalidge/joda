import { describe, expect, it } from "vitest";
import { epochScale, linePath, mapPoints } from "./lineChart";

const SIZE = { width: 100, height: 100, pad: 0 };

describe("the epoch charts' lines", () => {
  it("joins epochs that follow each other", () => {
    const points = [{ epoch: 1, value: 0 }, { epoch: 2, value: 0.5 }];
    expect(linePath(points, epochScale(points, SIZE))).toBe("M0.0,100.0 L100.0,0.0");
  });

  it("breaks the line at a missing epoch instead of bridging it", () => {
    const points = mapPoints([
      { epoch: 1, map50_95: 0.1 }, { epoch: 2, map50_95: null }, { epoch: 3, map50_95: 0.2 }, { epoch: 4, map50_95: 0.3 },
    ]);
    expect(linePath(points, epochScale(points, SIZE)).split(" ").map((s) => s[0])).toEqual(["M", "M", "L"]);
  });

  it("leaves room for the epochs still planned", () => {
    const points = [{ epoch: 1, value: 0.1 }, { epoch: 2, value: 0.2 }];
    const scale = epochScale(points, SIZE, 11);
    expect(scale.lastEpoch).toBe(11);
    expect(scale.x(6)).toBe(50);
  });
});
