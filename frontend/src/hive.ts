/**
 * The Project log as a wall of hexagonal bricks: a stack per step, Pool, Annotations and Models,
 * each a honeycomb built from the bottom up, oldest brick first.
 *
 * Bricks are flat-topped hexagons. Columns sit three quarters of a brick apart and every odd
 * column half a brick higher, so neighbouring columns interlock as in a beehive. A stack fills
 * its bottom row left to right, then the row above.
 */

export type Stack = "pool" | "annotations" | "models";
export const STACKS: Stack[] = ["pool", "annotations", "models"];

/** A brick's width; its height is that of a regular hexagon this wide. */
export const BRICK_WIDTH = 24;
export const BRICK_HEIGHT = (BRICK_WIDTH * Math.sqrt(3)) / 2;
/** Room under the stacks for their names. */
export const LABEL_SPACE = 16;
const STACK_GAP = BRICK_WIDTH;

export type Point = { x: number; y: number };

export type Brick<T> = { item: T; at: Point };

export type HiveLayout<T> = {
  columns: number; // per stack, the same for all three so every brick is the same size
  width: number;
  height: number;
  /** Each stack's bricks, oldest first, with their middles. */
  bricks: Record<Stack, Brick<T>[]>;
  /** Each stack's middle, along the bottom, for its name. */
  middles: Record<Stack, number>;
};

/**
 * Where every brick goes; `stacks` holds each stack's items, oldest first. Stacks stay at most
 * `maxRows` high by growing wider, and are at least `minColumns` wide so a few bricks still read as a wall.
 */
export function hiveLayout<T>(stacks: Record<Stack, T[]>, maxRows = 8, minColumns = 3): HiveLayout<T> {
  const most = Math.max(0, ...STACKS.map((s) => stacks[s].length));
  const columns = Math.max(minColumns, Math.ceil(most / maxRows));
  const rows = Math.max(1, Math.ceil(most / columns));
  const stackWidth = BRICK_WIDTH + (columns - 1) * 0.75 * BRICK_WIDTH;
  const width = STACKS.length * stackWidth + (STACKS.length - 1) * STACK_GAP;
  // the odd columns stand half a brick higher
  const height = rows * BRICK_HEIGHT + (columns > 1 ? BRICK_HEIGHT / 2 : 0) + LABEL_SPACE;
  const bottom = height - LABEL_SPACE;

  const bricks = {} as Record<Stack, Brick<T>[]>;
  const middles = {} as Record<Stack, number>;
  STACKS.forEach((stack, s) => {
    const left = s * (stackWidth + STACK_GAP);
    middles[stack] = left + stackWidth / 2;
    bricks[stack] = stacks[stack].map((item, i) => {
      const row = Math.floor(i / columns);
      const column = i % columns;
      const at = {
        x: left + BRICK_WIDTH / 2 + column * 0.75 * BRICK_WIDTH,
        y: bottom - BRICK_HEIGHT / 2 - row * BRICK_HEIGHT - (column % 2 === 1 ? BRICK_HEIGHT / 2 : 0),
      };
      return { item, at };
    });
  });
  return { columns, width, height, bricks, middles };
}

/** How many columns each stack can have for the hive to be at most `width` wide (in layout units); at least 3. */
export function columnsThatFit(width: number, minColumns = 3): number {
  const perStack = (width - (STACKS.length - 1) * STACK_GAP) / STACKS.length; // BRICK_WIDTH + (columns - 1) × ¾ of one
  const columns = Math.floor((perStack - BRICK_WIDTH) / (0.75 * BRICK_WIDTH)) + 1;
  return Math.max(minColumns, Number.isFinite(columns) ? columns : minColumns);
}

/** A brick's outline around its middle, a little smaller than its cell so mortar shows between bricks. */
export function brickPoints({ x, y }: Point, scale = 0.9): string {
  const w = (BRICK_WIDTH / 2) * scale;
  const h = (BRICK_HEIGHT / 2) * scale;
  const corners: [number, number][] = [
    [x - w, y], [x - w / 2, y - h], [x + w / 2, y - h], [x + w, y], [x + w / 2, y + h], [x - w / 2, y + h],
  ];
  return corners.map(([px, py]) => `${px.toFixed(2)},${py.toFixed(2)}`).join(" ");
}
