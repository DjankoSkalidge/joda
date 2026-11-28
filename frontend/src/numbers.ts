import type { PoolSummary } from "./api/client";

/** Images that can be annotated: every image but the Discarded ones. */
export function usableImages(pool: PoolSummary): number {
  return pool.images.total - pool.images.discarded;
}

/** The share of usable images annotated for the whole Label set, with or without Boxes. */
export function annotatedShare(pool: PoolSummary): number | null {
  const usable = usableImages(pool);
  return usable === 0 ? null : (pool.images.annotated + pool.images.background) / usable;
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
