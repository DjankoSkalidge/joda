import { describe, expect, test } from "vitest";
import { BRICK_HEIGHT, BRICK_WIDTH, LABEL_SPACE, columnsThatFit, hiveLayout, type Point } from "./hive";

/** Stacks of `pool`, `annotations` and `models` bricks; the middles, oldest first. */
function middles(pool: number, annotations: number, models: number, maxRows?: number) {
  const items = (n: number) => Array.from({ length: n }, (_, i) => i);
  const layout = hiveLayout({ pool: items(pool), annotations: items(annotations), models: items(models) }, maxRows);
  const at = (stack: "pool" | "annotations" | "models"): Point[] => layout.bricks[stack].map((b) => b.at);
  return { ...layout, pool: at("pool"), annotations: at("annotations"), models: at("models") };
}

describe("hiveLayout", () => {
  test("a stack fills its bottom row first, odd columns half a brick higher", () => {
    const layout = middles(4, 0, 0);
    const [first, second, third, fourth] = layout.pool as [Point, Point, Point, Point];
    const bottom = layout.height - LABEL_SPACE - BRICK_HEIGHT / 2;

    expect(layout.columns).toBe(3);
    expect(first).toEqual({ x: BRICK_WIDTH / 2, y: bottom });
    expect(second.y).toBeCloseTo(bottom - BRICK_HEIGHT / 2);
    expect(third.y).toBeCloseTo(bottom);
    expect(second.x - first.x).toBeCloseTo(0.75 * BRICK_WIDTH); // neighbouring columns interlock
    expect(fourth).toEqual({ x: first.x, y: bottom - BRICK_HEIGHT }); // the next row, above the first brick
  });

  test("no two bricks overlap", () => {
    const layout = middles(30, 17, 9);
    const all = [...layout.pool, ...layout.annotations, ...layout.models];
    for (const [i, a] of all.entries()) {
      for (const b of all.slice(i + 1)) {
        expect(Math.hypot(a.x - b.x, a.y - b.y)).toBeGreaterThan(BRICK_HEIGHT * 0.99);
      }
    }
  });

  test("the stacks grow wider rather than higher than the most rows, all as wide as each other", () => {
    const layout = middles(2, 100, 5, 8);

    expect(layout.columns).toBe(13); // 100 bricks in at most 8 rows
    const rows = new Set(layout.annotations.map((_, i) => Math.floor(i / layout.columns)));
    expect(rows.size).toBe(8);
    expect(layout.middles.pool).toBeLessThan(layout.middles.annotations);
    expect(layout.middles.annotations).toBeLessThan(layout.middles.models);
  });

  test("the stacks take as many columns as fit the room, and never fewer than 3", () => {
    const items = (n: number) => Array.from({ length: n }, (_, i) => i);
    const width = (columns: number) => hiveLayout({ pool: items(1), annotations: [], models: [] }, 8, columns).width;

    for (const room of [250, 400, 437.5]) {
      const columns = columnsThatFit(room);
      expect(width(columns)).toBeLessThanOrEqual(room);
      expect(width(columns + 1)).toBeGreaterThan(room);
    }
    expect(columnsThatFit(0)).toBe(3); // not measured yet, or a very narrow panel
  });
});
