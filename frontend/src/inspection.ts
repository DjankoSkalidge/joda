// What an Inspection in the page shows, apart from React (ADR 0041): the status line, the busy
// text, and where a box and its tag sit on the image. Boxes are normalised to the upright image.
import type { InspectionState, InspectionView, GroundTruthBox, RunDetail } from "./api/client";
import { count as countOf } from "./numbers";

/**
 * An Inspection request's `on` for the Test reserve: as it is now for a run trained from the Pool (ADR 0027);
 * otherwise the run's own test Split, the only test images it has.
 */
export function reserveOn(detail: RunDetail | undefined): "test_reserve" | "test" {
  return detail?.from_pool ? "test_reserve" : "test";
}

/** The Confidence threshold's step for + and −, as in the inspect window. */
export const THRESHOLD_STEP = 0.05;

/** A threshold kept within the slider's range, to two decimals, as the server keeps it. */
export function clampThreshold(value: number, lowest: number, highest: number): number {
  return Math.round(Math.min(Math.max(value, lowest), highest) * 100) / 100;
}

/** Only Mistakes' word for the current image, as the window's status line says it (ADR 0025). */
export function mistakeText(view: InspectionView, threshold: number): string {
  if (!view.mistakes) return "not judged";
  const { missed, extra } = view.mistakes;
  if (missed === 0 && extra === 0) return `not a Mistake at ${threshold.toFixed(2)}`;
  return `${missed} missed · ${extra} extra`;
}

/** The status line's parts, in the window's order; `view` is null while the image's Predictions are not known yet. */
export function statusParts(state: InspectionState, view: InspectionView | null): string[] {
  const parts = [`${state.position} / ${state.total}`, state.image, `threshold ${state.threshold.toFixed(2)}`];
  if (view) {
    const count = view.predictions.length;
    parts.push(countOf(count, "Prediction"));
    if (state.tiled) parts.push(`tiles on: ${view.predictions.filter((p) => p.from_tiles).length} from tiles`);
    if (view.ground_truth_status) parts.push(`[${view.ground_truth_status}]`);
    if (state.only_mistakes) parts.push(mistakeText(view, state.threshold));
  }
  if (state.is_marked) parts.push("MARKED");
  return parts;
}

/** What the Inspection is doing in the background, in words; null when it waits for the page. */
export function busyText(state: InspectionState): string | null {
  const busy = state.busy;
  if (!busy) return null;
  if (busy.kind === "scan") return `checking ${busy.checking ?? "…"} / ${state.total} for Mistakes…  Esc stops`;
  return busy.kind === "tiles" ? "running the model on tiles…" : "running the model…";
}

/** A box as percentages of the image, for an absolutely placed element. */
export function boxRect(box: GroundTruthBox): { left: string; top: string; width: string; height: string } {
  const pct = (n: number) => `${(n * 100).toFixed(3)}%`;
  return { left: pct(box.cx - box.w / 2), top: pct(box.cy - box.h / 2), width: pct(box.w), height: pct(box.h) };
}

/**
 * Where a box's tag goes: a Prediction's above it, a Ground Truth Box's below it (as in the window),
 * each inside the box when there is no room outside the image.
 */
export function tagPlace(box: GroundTruthBox, groundTruth: boolean): "above" | "below" | "inside-top" | "inside-bottom" {
  const room = 0.04; // about a tag's height on a fitted image
  if (groundTruth) return box.cy + box.h / 2 + room <= 1 ? "below" : "inside-bottom";
  return box.cy - box.h / 2 - room >= 0 ? "above" : "inside-top";
}

/** The page's address while it shows an Inspection (ADR 0041). */
export function inspectionPath(id: string): string {
  return `/inspections/${encodeURIComponent(id)}`;
}

/** The Inspection an address names, or null. */
export function inspectionIn(path: string): string | null {
  const match = /^\/inspections\/([^/]+)\/?$/.exec(path);
  return match?.[1] ? decodeURIComponent(match[1]) : null;
}
