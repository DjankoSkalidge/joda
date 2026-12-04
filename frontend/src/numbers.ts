import type { PoolSummary, RunDetail, RunSummary } from "./api/client";

/** Images that can be annotated: every image but the Discarded ones. */
export function usableImages(pool: PoolSummary): number {
  return pool.images.total - pool.images.discarded;
}

/** The share of usable images annotated for the whole Label set, with or without Boxes. */
export function annotatedShare(pool: PoolSummary): number | null {
  const usable = usableImages(pool);
  return usable === 0 ? null : (pool.images.annotated + pool.images.background) / usable;
}

/** "1 image", "1,204 images": a count with its noun, one or many. */
export function count(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString()} ${n === 1 ? one : many}`;
}

/** Why the Pool cannot be changed now: another jdas command holds it; null when none does. */
export function poolBusy(pool: PoolSummary | undefined): string | null {
  return pool?.open_in ? `The Pool is open in ${pool.open_in.command ?? "another jdas command"}` : null;
}

/** The runs with an ONNX export, newest first: those that can inspect, suggest and be quantized. */
export function exportedRuns(runs: RunSummary[]): RunSummary[] {
  return runs.filter((run) => run.onnx).reverse();
}

type GpuUser = Pick<RunSummary, "name" | "state" | "testing" | "quantizing">;

/** The run using the GPU now, and what it does: training, being tested or being quantized; null when none. */
export function busyRun<R extends GpuUser>(runs: R[] | undefined): { run: R; doing: "training" | "testing" | "quantizing" } | null {
  const run = runs?.find((r) => r.state === "running" || r.testing);
  if (!run) return null;
  return { run, doing: run.state === "running" ? "training" : run.quantizing ? "quantizing" : "testing" };
}

/** The epochs a run was set to train for, when its settings say. */
export function plannedEpochs(detail: Pick<RunDetail, "settings"> | undefined): number | null {
  return typeof detail?.settings?.epochs === "number" ? detail.settings.epochs : null;
}

export function formatPercent(share: number): string {
  if (share > 0 && share < 0.01) return "<1%";
  if (share < 1 && share > 0.99) return ">99%";
  return `${Math.round(share * 100)}%`;
}

export function formatScore(value: number | null | undefined): string {
  return value === null || value === undefined ? "–" : value.toFixed(3);
}

export function formatWhen(iso: string | null | undefined): string {
  if (!iso) return "";
  const date = new Date(iso);
  const today = new Date();
  const sameDay = date.toDateString() === today.toDateString();
  return sameDay
    ? date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : date.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function formatDuration(fromIso: string | null | undefined, toIso: string | null | undefined): string {
  if (!fromIso) return "";
  const ms = (toIso ? new Date(toIso) : new Date()).getTime() - new Date(fromIso).getTime();
  if (!(ms >= 0)) return "";
  const minutes = Math.round(ms / 60000);
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  return `${hours} h ${minutes % 60} min`;
}

/** How long something took, or "… so far" while it has not ended. */
export function formatTook(fromIso: string | null | undefined, toIso: string | null | undefined): string {
  const duration = formatDuration(fromIso, toIso);
  return duration && !toIso ? `${duration} so far` : duration;
}

/** A whole number from a form field, or null when empty. */
export function intOrNull(text: string): number | null {
  const trimmed = text.trim();
  return trimmed === "" ? null : Number.parseInt(trimmed, 10);
}

export function floatOrNull(text: string): number | null {
  const trimmed = text.trim();
  return trimmed === "" ? null : Number.parseFloat(trimmed);
}

/** Comma- or line-separated entries, trimmed, without empty ones. */
export function listOf(text: string): string[] {
  return text
    .split(/[\n,]/)
    .map((entry) => entry.trim())
    .filter((entry) => entry !== "");
}
