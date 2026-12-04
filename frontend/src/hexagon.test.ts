import { describe, expect, test } from "vitest";
import { hexagonPoints } from "./hexagon";

describe("hexagonPoints", () => {
  test("a regular flat-topped hexagon: side corners, top and bottom edges half as wide", () => {
    expect(hexagonPoints(10, 10, 4, 3)).toBe("6,10 8,7 12,7 14,10 12,13 8,13");
  });

  test("a stretched one keeps its top edge `inset` in from the side corners", () => {
    // the Inspect button's shape, as it was written out by hand
    expect(hexagonPoints(50, 17, 48, 15, 11).split(" ").sort()).toEqual("13,2 87,2 98,17 87,32 13,32 2,17".split(" ").sort());
  });
});
