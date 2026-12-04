// What part of the image each view shows (ADR 0050): the whole image, and a crop around the Box.
import type { SortBox } from "./client";

type BoxModel = Pick<SortBox, "label" | "cx" | "cy" | "w" | "h">;

/** A rectangle in normalised image coordinates (0-1): left, top, width, height. */
export type Region = { x: number; y: number; w: number; h: number };

export const WHOLE: Region = { x: 0, y: 0, w: 1, h: 1 };

/** The margin around the Box in the crop, as a share of the Box's size on each side. */
export const MARGIN = 0.5;
/** The crop is never smaller than this share of the image, so a tiny Box still shows what is around it. */
export const MIN_SHARE = 0.12;

/** The crop around `box`: the Box with MARGIN on every side, at least MIN_SHARE of the image, inside it. */
export function cropAround(box: BoxModel): Region {
  const w = Math.min(1, Math.max(box.w * (1 + 2 * MARGIN), MIN_SHARE));
  const h = Math.min(1, Math.max(box.h * (1 + 2 * MARGIN), MIN_SHARE));
  const x = Math.min(Math.max(box.cx - w / 2, 0), 1 - w);
  const y = Math.min(Math.max(box.cy - h / 2, 0), 1 - h);
  return { x, y, w, h };
}
