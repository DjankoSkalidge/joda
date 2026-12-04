// Where the image sits on the stage, and the maths between screen points and Boxes.
// A Box is YOLO-style: centre, width and height, normalised to the image (0-1), as jdas stores it.

export type Size = { w: number; h: number };
export type Point = { x: number; y: number };
/** Screen = (x, y) + image pixel × s. */
export type View = { s: number; x: number; y: number };
/** `values`: its Attributes' Choices (ADR 0050), carried along as they came; a new Label drops them. */
export type Box = { label: string; cx: number; cy: number; w: number; h: number; values?: Record<string, string> };

/** A Box's Label, geometry and values: what the page edits and sends back, whatever else the server said of it. */
export function plainBox(box: Box): Box & { values: Record<string, string> } {
  return { label: box.label, cx: box.cx, cy: box.cy, w: box.w, h: box.h, values: box.values ?? {} };
}

/** Whether two Boxes are the same: a Suggestion moved, resized or given another Label is no longer one (ADR 0045). */
export function sameBox(a: Box, b: Box): boolean {
  return a.label === b.label && a.cx === b.cx && a.cy === b.cy && a.w === b.w && a.h === b.h;
}
export type Rect = { x0: number; y0: number; x1: number; y1: number };
export type Corner = "nw" | "ne" | "sw" | "se";

/** How far in one can zoom, beyond fitting the whole image. */
export const MAX_ZOOM = 8;
/** Drags smaller than this, in screen pixels, are taps, as in the annotate window. */
export const MIN_DRAG_PX = 4;
/** Coordinates are stored with this many decimals, as by annotate. */
const PRECISION = 6;

/** The whole image, as large as fits, centred. */
export function fit(image: Size, stage: Size): View {
  const s = Math.min(stage.w / image.w, stage.h / image.h);
  return { s, x: (stage.w - image.w * s) / 2, y: (stage.h - image.h * s) / 2 };
}

export function isZoomed(view: View, image: Size, stage: Size): boolean {
  return view.s > fit(image, stage).s * 1.01;
}

/** Keeps the scale between fitting and MAX_ZOOM, and the image on the stage: centred while it is smaller. */
export function clampView(view: View, image: Size, stage: Size): View {
  const least = fit(image, stage).s;
  const s = Math.min(Math.max(view.s, least), least * MAX_ZOOM);
  const axis = (offset: number, shown: number, room: number) =>
    shown <= room ? (room - shown) / 2 : Math.min(0, Math.max(room - shown, offset));
  return { s, x: axis(view.x, image.w * s, stage.w), y: axis(view.y, image.h * s, stage.h) };
}

/** Zoom by `factor` keeping the image point under `at` where it is. */
export function zoomAt(view: View, image: Size, stage: Size, factor: number, at: Point): View {
  const s = view.s * factor;
  return clampView({ s, x: at.x - (at.x - view.x) * factor, y: at.y - (at.y - view.y) * factor }, image, stage);
}

export function panBy(view: View, image: Size, stage: Size, dx: number, dy: number): View {
  return clampView({ s: view.s, x: view.x + dx, y: view.y + dy }, image, stage);
}

/** A pinch: from `start` (two fingers at a and b) to the fingers now at c and d. */
export function pinch(start: View, image: Size, stage: Size, a: Point, b: Point, c: Point, d: Point): View {
  const before = Math.hypot(b.x - a.x, b.y - a.y);
  const after = Math.hypot(d.x - c.x, d.y - c.y);
  const factor = before > 0 ? after / before : 1;
  const from = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  const to = { x: (c.x + d.x) / 2, y: (c.y + d.y) / 2 };
  // The image point under the fingers' middle stays under it, at the new scale.
  const s = start.s * factor;
  return clampView({ s, x: to.x - (from.x - start.x) * factor, y: to.y - (from.y - start.y) * factor }, image, stage);
}

/** A screen point as a normalised image point, clamped to the image. */
export function toImage(view: View, image: Size, p: Point): Point {
  const clamp = (v: number) => Math.min(1, Math.max(0, v));
  return { x: clamp((p.x - view.x) / (image.w * view.s)), y: clamp((p.y - view.y) / (image.h * view.s)) };
}

export function corners(box: Box): Rect {
  return { x0: box.cx - box.w / 2, y0: box.cy - box.h / 2, x1: box.cx + box.w / 2, y1: box.cy + box.h / 2 };
}

const round = (v: number) => Math.round(v * 10 ** PRECISION) / 10 ** PRECISION;

/** A Box from two normalised corners in any order, clamped to the image. */
export function fromCorners(label: string, a: Point, b: Point): Box {
  const clamp = (v: number) => Math.min(1, Math.max(0, v));
  const [x0, x1] = [clamp(Math.min(a.x, b.x)), clamp(Math.max(a.x, b.x))];
  const [y0, y1] = [clamp(Math.min(a.y, b.y)), clamp(Math.max(a.y, b.y))];
  return { label, cx: round((x0 + x1) / 2), cy: round((y0 + y1) / 2), w: round(x1 - x0), h: round(y1 - y0) };
}

export function boxOnScreen(view: View, image: Size, box: Box): Rect {
  const r = corners(box);
  const sx = image.w * view.s;
  const sy = image.h * view.s;
  return { x0: view.x + r.x0 * sx, y0: view.y + r.y0 * sy, x1: view.x + r.x1 * sx, y1: view.y + r.y1 * sy };
}

/** The Box a drag from `a` to `b` (screen points) draws, or null for a drag too small to mean one. */
export function boxFromDrag(view: View, image: Size, label: string, a: Point, b: Point): Box | null {
  const p = toImage(view, image, a);
  const q = toImage(view, image, b);
  const wide = Math.abs(q.x - p.x) * image.w * view.s;
  const high = Math.abs(q.y - p.y) * image.h * view.s;
  if (wide < MIN_DRAG_PX || high < MIN_DRAG_PX) return null;
  return fromCorners(label, p, q);
}

/** The topmost (last drawn) Box containing the normalised point, or -1. */
export function boxAt(boxes: Box[], p: Point): number {
  for (let i = boxes.length - 1; i >= 0; i--) {
    const r = corners(boxes[i] as Box);
    if (p.x >= r.x0 && p.x <= r.x1 && p.y >= r.y0 && p.y <= r.y1) return i;
  }
  return -1;
}

/** The corner of a Box on screen within `reach` of the point, nearest first. */
export function cornerAt(rect: Rect, p: Point, reach: number): Corner | null {
  const options: [Corner, number, number][] = [
    ["nw", rect.x0, rect.y0], ["ne", rect.x1, rect.y0], ["sw", rect.x0, rect.y1], ["se", rect.x1, rect.y1],
  ];
  let best: Corner | null = null;
  let nearest = reach;
  for (const [corner, x, y] of options) {
    const d = Math.hypot(p.x - x, p.y - y);
    if (d <= nearest) [best, nearest] = [corner, d];
  }
  return best;
}

/** `box` with one corner moved to the normalised point; the opposite corner stays. */
export function resize(box: Box, corner: Corner, p: Point): Box {
  const r = corners(box);
  const fixed = { x: corner.endsWith("w") ? r.x1 : r.x0, y: corner.startsWith("n") ? r.y1 : r.y0 };
  return { ...fromCorners(box.label, fixed, p), values: box.values };
}

/** `box` moved by a normalised distance, kept on the image whole. */
export function move(box: Box, dx: number, dy: number): Box {
  const cx = Math.min(1 - box.w / 2, Math.max(box.w / 2, box.cx + dx));
  const cy = Math.min(1 - box.h / 2, Math.max(box.h / 2, box.cy + dy));
  return { ...box, cx: round(cx), cy: round(cy) };
}
