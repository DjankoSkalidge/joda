/**
 * The Project log as a wall of hexagonal bricks: a stack per step, Pool, Annotations and Models,
 * each a honeycomb built from the bottom up, oldest brick first.
 *
 * Bricks are flat-topped hexagons. Columns sit three quarters of a brick apart and every odd
 * column half a brick higher, so neighbouring columns interlock as in a beehive. A stack fills
 * its bottom row left to right, then the row above. A stack with more bricks is wider, so the
 * three stand about as high and the hive stays low.
 */

import { hexagonPoints } from "./hexagon";

export type Stack = "pool" | "annotations" | "models";
export const STACKS: Stack[] = ["pool", "annotations", "models"];

/** A brick's width; its height is that of a regular hexagon this wide. */
export const BRICK_WIDTH = 24;
export const BRICK_HEIGHT = (BRICK_WIDTH * Math.sqrt(3)) / 2;
/** Room under the stacks for their names. */
export const LABEL_SPACE = 16;
const STACK_GAP = BRICK_WIDTH;

export type Point = { x: number; y: number };

type Brick<T> = { item: T; at: Point };

type HiveLayout<T> = {
  /** Each stack's columns: a stack with more bricks is wider, so the stacks stand about as high. */
  columns: Record<Stack, number>;
  /** How many rows the highest stack has. */
  rows: number;
  width: number;
  height: number;
  /** Each stack's bricks, oldest first, with their middles. */
  bricks: Record<Stack, Brick<T>[]>;
  /** Each stack's middle, along the bottom, for its name. */
  middles: Record<Stack, number>;
};

/** The fewest columns a stack has, so its name still fits under it and a few bricks still read as a wall. */
export const MIN_COLUMNS = 2;

/** How wide a stack of this many columns is, in layout units. */
function stackWidth(columns: number): number {
  return BRICK_WIDTH + (columns - 1) * 0.75 * BRICK_WIDTH;
}

/** How many columns the three stacks can have together for the hive to be at most `room` wide (in layout units). */
export function columnsThatFit(room: number): number {
  // three stacks of BRICK_WIDTH + (columns - 1) × ¾ of one, and the gaps between them
  const columns = Math.floor((room - (STACKS.length - 1) * STACK_GAP - STACKS.length * BRICK_WIDTH) / (0.75 * BRICK_WIDTH)) + STACKS.length;
  return Number.isFinite(columns) ? Math.max(0, columns) : 0;
}

/**
 * Where every brick goes; `stacks` holds each stack's items, oldest first. The hive is as low as
 * `room` (its width in layout units) lets it be: the columns that fit are shared out so each
 * stack is as wide as its bricks need, and the stacks stand about as high as each other. Where
 * even `maxRows` rows do not fit the room, the stacks grow wider than it instead of higher.
 */
export function hiveLayout<T>(stacks: Record<Stack, T[]>, room = 0, maxRows = 8): HiveLayout<T> {
  const counts = STACKS.map((s) => stacks[s].length);
  const needed = (rows: number) => counts.map((n) => Math.max(MIN_COLUMNS, Math.ceil(n / rows)));
  const fit = columnsThatFit(room);
  let wanted = Math.max(1, ...counts.map((n) => Math.ceil(n / MIN_COLUMNS))); // the rows all stacks at their narrowest take
  for (let rows = 1; rows <= wanted; rows++) {
    if (needed(rows).reduce((a, b) => a + b, 0) <= fit) {
      wanted = rows;
      break;
    }
  }
  const perStack = needed(Math.min(wanted, maxRows));
  const columns = Object.fromEntries(STACKS.map((s, i) => [s, perStack[i]])) as Record<Stack, number>;
  const rows = Math.max(1, ...STACKS.map((s) => Math.ceil(stacks[s].length / columns[s])));

  const widths = STACKS.map((s) => stackWidth(columns[s]));
  const width = widths.reduce((a, b) => a + b, 0) + (STACKS.length - 1) * STACK_GAP;
  // the odd columns stand half a brick higher
  const height = rows * BRICK_HEIGHT + BRICK_HEIGHT / 2 + LABEL_SPACE;
  const bottom = height - LABEL_SPACE;

  const bricks = {} as Record<Stack, Brick<T>[]>;
  const middles = {} as Record<Stack, number>;
  let left = 0;
  STACKS.forEach((stack, s) => {
    const across = columns[stack];
    const from = left;
    middles[stack] = from + widths[s]! / 2;
    bricks[stack] = stacks[stack].map((item, i) => {
      const row = Math.floor(i / across);
      const column = i % across;
      const at = {
        x: from + BRICK_WIDTH / 2 + column * 0.75 * BRICK_WIDTH,
        y: bottom - BRICK_HEIGHT / 2 - row * BRICK_HEIGHT - (column % 2 === 1 ? BRICK_HEIGHT / 2 : 0),
      };
      return { item, at };
    });
    left += widths[s]! + STACK_GAP;
  });
  return { columns, rows, width, height, bricks, middles };
}

/** A brick's outline around its middle, a little smaller than its cell so mortar shows between bricks. */
export function brickPoints({ x, y }: Point, scale = 0.9): string {
  return hexagonPoints(x, y, (BRICK_WIDTH / 2) * scale, (BRICK_HEIGHT / 2) * scale);
}
