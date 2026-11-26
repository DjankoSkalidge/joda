import { describe, expect, test } from "vitest";
import type { PoolSummary } from "./api/client";
import { boxSlices, poolSlices, shadeOf, sliceMiddles, slicePaths, slicesOf } from "./pie";

const slice = (name: string, value: number) => ({ name, value });

describe("slicesOf", () => {
  test("keeps the order given and drops empty slices", () => {
    expect(slicesOf([slice("a", 1), slice("b", 0), slice("c", 3)])).toEqual([slice("a", 1), slice("c", 3)]);
  });

  test("past the limit, the smallest fold into one slice, the rest keep their order", () => {
    const items = [slice("a", 1), slice("b", 9), slice("c", 2), slice("d", 8)];
    expect(slicesOf(items, 3)).toEqual([slice("b", 9), slice("d", 8), { name: "2 more", value: 3, other: true }]);
  });

  test("exactly at the limit nothing folds", () => {
    expect(slicesOf([slice("a", 1), slice("b", 2)], 2)).toHaveLength(2);
  });
});

describe("from the Pool", () => {
  const pool = {
    source_folders: [
      { path: "/data/farm", name: "farm", parent: null, images: 10, annotated: 0, left_out: false },
      { path: "/data/farm/north", name: "north", parent: "/data/farm", images: 5, annotated: 0, left_out: false },
      { path: "by-hand", name: "by hand", parent: null, images: 0, annotated: 0, left_out: false },
    ],
    label_counts: [
      { label: "cow", boxes: 7, images: 3, checked: 3 },
      { label: "sheep", boxes: 0, images: 0, checked: 3 },
    ],
  } as unknown as PoolSummary;

  test("a Source folder is named with the folders it lies in", () => {
    expect(poolSlices(pool)).toEqual([slice("farm", 10), slice("farm/north", 5)]);
  });

  test("Boxes per Label leave out Labels with none", () => {
    expect(boxSlices(pool)).toEqual([slice("cow", 7)]);
  });
});

describe("slicePaths", () => {
  test("one slice for everything is a whole circle", () => {
    expect(slicePaths([4], 10)).toEqual(["M0,-10 A10,10 0 1 1 0,10 A10,10 0 1 1 0,-10 Z"]);
  });

  test("a slice over half the circle takes the large arc", () => {
    const [big, small] = slicePaths([3, 1], 10);
    expect(big).toContain(" 0 1 1 ");
    expect(small).toContain(" 0 0 1 ");
  });

  test("nothing to draw for no values", () => {
    expect(slicePaths([0, 0], 10)).toEqual([]);
  });
});

describe("sliceMiddles", () => {
  test("each slice's middle, in turns from 12 o'clock, with its share", () => {
    expect(sliceMiddles([1, 1, 2])).toEqual([
      { turn: 0.125, share: 0.25 },
      { turn: 0.375, share: 0.25 },
      { turn: 0.75, share: 0.5 },
    ]);
  });
});

describe("shadeOf", () => {
  const shades = (count: number) => Array.from({ length: count }, (_, i) => shadeOf(i, count));

  test("light and dark take turns", () => {
    expect(shades(4)).toEqual(["light", "dark", "light", "dark"]);
  });

  test("with an odd count, the last wedge, next to the first, takes the middle shade", () => {
    expect(shades(3)).toEqual(["light", "dark", "middle"]);
  });

  test("one wedge alone is light", () => {
    expect(shades(1)).toEqual(["light"]);
  });
});
