// What a finger's swipe across the image means, and how far along it is.

import type { Size } from "./view";

/** Left: Save & Next; right: Back; up: Skip; down: Discard. */
export type Swipe = "save" | "previous" | "skip" | "discard";

/** A touch held still this long starts drawing a Box. */
export const HOLD_MS = 350;
/** A touch that moves less than this is a tap (or still a hold). */
export const TAP_SLOP = 10;
/** Two taps this close in time are a double tap: zoom in, or back out. */
export const DOUBLE_TAP_MS = 300;

export const SWIPES: Record<Swipe, { name: string; arrow: string }> = {
  save: { name: "Save & Next", arrow: "←" },
  previous: { name: "Back", arrow: "→" },
  skip: { name: "Skip", arrow: "↑" },
  discard: { name: "Discard", arrow: "↓" },
};

/** How far a swipe must go: a fifth of the stage, between 60 and 140 pixels. */
export function swipeDistance(stage: Size, horizontal: boolean): number {
  const room = horizontal ? stage.w : stage.h;
  return Math.min(140, Math.max(60, room * 0.2));
}

function direction(dx: number, dy: number): Swipe | null {
  const ax = Math.abs(dx);
  const ay = Math.abs(dy);
  if (ax === 0 && ay === 0) return null;
  // Mostly sideways or mostly up/down: a diagonal means nothing.
  if (ax >= ay * 1.4) return dx < 0 ? "save" : "previous";
  if (ay >= ax * 1.4) return dy < 0 ? "skip" : "discard";
  return null;
}

/** The swipe so far and how far along it is (1: far enough to happen on release). */
export function swipeProgress(dx: number, dy: number, stage: Size): { swipe: Swipe | null; progress: number } {
  const swipe = direction(dx, dy);
  if (!swipe) return { swipe: null, progress: 0 };
  const horizontal = swipe === "save" || swipe === "previous";
  const progress = Math.min(1, Math.abs(horizontal ? dx : dy) / swipeDistance(stage, horizontal));
  return { swipe, progress };
}

/** What a finger lifted after moving (dx, dy) in `ms` does: far enough, or a quick flick of half that. */
export function swipeOf(dx: number, dy: number, ms: number, stage: Size): Swipe | null {
  const { swipe, progress } = swipeProgress(dx, dy, stage);
  if (!swipe) return null;
  if (progress >= 1) return swipe;
  const speed = Math.hypot(dx, dy) / Math.max(ms, 1);
  return progress >= 0.5 && speed >= 0.6 ? swipe : null;
}
