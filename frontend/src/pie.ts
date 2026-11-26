// The pie charts a hexagon shows on hover: the Pool's Source folders by images, and Boxes per Label.
import type { PoolSummary } from "./api/client";
import { ancestors } from "./sourceFolders";

export type Slice = { name: string; value: number; other?: boolean };

/** At most this many slices; past it the smallest fold into one "other" slice (there are six series colors). */
export const MAX_SLICES = 6;

/**
 * The slices to draw, in the order given (so a slice keeps its place and color as counts change):
 * empty ones dropped, and past MAX_SLICES the biggest MAX_SLICES - 1 kept and the rest summed as "other".
 */
export function slicesOf(items: Slice[], max = MAX_SLICES): Slice[] {
  const kept = items.filter((item) => item.value > 0);
  if (kept.length <= max) return kept;
  const biggest = new Set([...kept].sort((a, b) => b.value - a.value).slice(0, max - 1));
  const rest = kept.filter((item) => !biggest.has(item));
  return [
    ...kept.filter((item) => biggest.has(item)),
    { name: `${rest.length} more`, value: rest.reduce((sum, item) => sum + item.value, 0), other: true },
  ];
}

/** The Pool's images per Source folder, each named with the listed folders it lies in. */
export function poolSlices(pool: PoolSummary): Slice[] {
  const folders = pool.source_folders;
  return slicesOf(
    folders.map((folder) => ({
      name: [...ancestors(folder, folders).reverse(), folder].map((f) => f.name).join("/"),
      value: folder.images,
    })),
  );
}

/** The Boxes per Label, in class-ID order. */
export function boxSlices(pool: PoolSummary): Slice[] {
  return slicesOf(pool.label_counts.map((count) => ({ name: count.label, value: count.boxes })));
}

/** The SVG path of each slice in a circle of radius `r` around 0,0, starting at 12 o'clock, clockwise. */
export function slicePaths(values: number[], r: number): string[] {
  const total = values.reduce((sum, v) => sum + v, 0);
  if (total <= 0) return [];
  const point = (turn: number) => {
    const angle = turn * 2 * Math.PI;
    return `${(r * Math.sin(angle)).toFixed(3)},${(-r * Math.cos(angle)).toFixed(3)}`;
  };
  let start = 0;
  return values.map((value) => {
    const share = value / total;
    const end = start + share;
    const path =
      share >= 1
        ? `M0,${-r} A${r},${r} 0 1 1 0,${r} A${r},${r} 0 1 1 0,${-r} Z` // a whole circle is two half arcs
        : `M0,0 L${point(start)} A${r},${r} 0 ${share > 0.5 ? 1 : 0} 1 ${point(end)} Z`;
    start = end;
    return path;
  });
}

/** Where each slice's middle lies, in turns from 12 o'clock clockwise, and its share of the whole. */
export function sliceMiddles(values: number[]): { turn: number; share: number }[] {
  const total = values.reduce((sum, v) => sum + v, 0);
  if (total <= 0) return [];
  let start = 0;
  return values.map((value) => {
    const share = value / total;
    const middle = { turn: start + share / 2, share };
    start += share;
    return middle;
  });
}

export type Shade = "light" | "dark" | "middle";

/**
 * A wedge's shade of its hexagon's tone: light and dark take turns around the pie; with an odd
 * number of wedges the last one, which also borders the first, takes the middle shade.
 */
export function shadeOf(index: number, count: number): Shade {
  if (count % 2 === 1 && count > 1 && index === count - 1) return "middle";
  return index % 2 === 0 ? "light" : "dark";
}
