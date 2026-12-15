import { describe, expect, test } from "vitest";
import { BRICK_HEIGHT, BRICK_WIDTH, LABEL_SPACE, MIN_COLUMNS, columnsThatFit, hiveLayout, type Point } from "./hive";

/** Stacks of `pool`, `annotations` and `models` bricks; the middles, oldest first. */
function middles(pool: number, annotations: number, models: number, room = 0, maxRows?: number) {
  const items = (n: number) => Array.from({ length: n }, (_, i) => i);
  const layout = hiveLayout({ pool: items(pool), annotations: items(annotations), models: items(models) }, room, maxRows);
  const at = (stack: "pool" | "annotations" | "models"): Point[] => layout.bricks[stack].map((b) => b.at);
  return { ...layout, pool: at("pool"), annotations: at("annotations"), models: at("models") };
}

describe("hiveLayout", () => {
  test("a stack fills its bottom row first, odd columns half a brick higher", () => {
    const layout = middles(7, 0, 0, 220); // room for 8 columns: 4 + 2 + 2, not 7 + 2 + 2
    const [first, second, third, , fifth] = layout.pool as Point[] as [Point, Point, Point, Point, Point];
    const bottom = layout.height - LABEL_SPACE - BRICK_HEIGHT / 2;

    expect(layout.columns.pool).toBe(4); // 7 bricks in 2 rows
    expect(first).toEqual({ x: BRICK_WIDTH / 2, y: bottom });
    expect(second.y).toBeCloseTo(bottom - BRICK_HEIGHT / 2);
    expect(third.y).toBeCloseTo(bottom);
    expect(second.x - first.x).toBeCloseTo(0.75 * BRICK_WIDTH); // neighbouring columns interlock
    expect(fifth).toEqual({ x: first.x, y: bottom - BRICK_HEIGHT }); // the next row, above the first brick
  });

  test("no two bricks overlap", () => {
    for (const room of [0, 300, 1000]) {
      const layout = middles(30, 17, 9, room);
      const all = [...layout.pool, ...layout.annotations, ...layout.models];
      for (const [i, a] of all.entries()) {
        for (const b of all.slice(i + 1)) {
          expect(Math.hypot(a.x - b.x, a.y - b.y)).toBeGreaterThan(BRICK_HEIGHT * 0.99);
        }
      }
    }
  });

  test("a stack with more bricks is wider, so the stacks stand about as high", () => {
    const room = 600;
    const layout = middles(5, 60, 10, room);

    expect(layout.width).toBeLessThanOrEqual(room);
    expect(layout.columns.annotations).toBeGreaterThan(layout.columns.models);
    expect(layout.columns.models).toBeGreaterThanOrEqual(layout.columns.pool);
    // as low as the room allows: a row fewer would need more columns than fit
    const fewer = layout.rows - 1;
    const needed = [5, 60, 10].reduce((sum, n) => sum + Math.max(MIN_COLUMNS, Math.ceil(n / fewer)), 0);
    expect(needed).toBeGreaterThan(columnsThatFit(room));
    // lower than with the same columns for every stack
    const same = Math.floor(columnsThatFit(room) / 3);
    expect(layout.rows).toBeLessThan(Math.ceil(60 / same));
  });

  test("a stack with few bricks or none keeps the fewest columns, so its name fits under it", () => {
    const layout = middles(0, 40, 1, 600);

    expect(layout.columns.pool).toBe(MIN_COLUMNS);
    expect(layout.columns.models).toBe(MIN_COLUMNS);
    expect(layout.middles.pool).toBeLessThan(layout.middles.annotations);
    expect(layout.middles.annotations).toBeLessThan(layout.middles.models);
  });

  test("where the most rows do not fit the room, the stacks grow wider than it rather than higher", () => {
    const layout = middles(2, 100, 5, 300, 8);

    expect(layout.rows).toBe(8);
    expect(layout.columns.annotations).toBe(13); // 100 bricks in 8 rows
    expect(layout.width).toBeGreaterThan(300);
  });

  test("the columns that fit make the hive at most as wide as the room", () => {
    const items = (n: number) => Array.from({ length: n }, (_, i) => i);
    for (const room of [250, 400, 437.5, 1000]) {
      const fit = columnsThatFit(room);
      // as many bricks as fill the columns that fit, one row high
      const layout = hiveLayout({ pool: items(MIN_COLUMNS), annotations: items(fit - 2 * MIN_COLUMNS), models: items(MIN_COLUMNS) }, room);
      expect(layout.rows).toBe(1);
      expect(layout.width).toBeLessThanOrEqual(room);
      expect(layout.width + 0.75 * BRICK_WIDTH).toBeGreaterThan(room); // one more column would not fit
    }
    expect(columnsThatFit(0)).toBe(0); // not measured yet
  });
});
