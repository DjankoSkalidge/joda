// Which scores compare when runs are shown side by side (Compare runs; ADR 0008, 0023).
// Kept apart from the component so the choice can be tested on its own.
import type { RunDetail, RunTest } from "./api/client";

/** A run, its color, and the test its scores come from: on the newest test set all the runs share, if any. */
export type Compared = { detail: RunDetail; color: string; test: RunTest | null };

/** Each run's test on the newest test set they all have a test on; without one, each run's newest test. */
export function pickTests(details: RunDetail[]): (RunTest | null)[] {
  const fingerprints = new Set(details[0]?.tests.map((t) => t.test_fingerprint).filter((f) => f !== null));
  const shared = [...fingerprints].filter((f) => details.every((d) => d.tests.some((t) => t.test_fingerprint === f)));
  const when = (f: string | null) =>
    Math.max(...details.flatMap((d) => d.tests.filter((t) => t.test_fingerprint === f).map((t) => Date.parse(t.date ?? "") || 0)));
  const newest = shared.sort((a, b) => when(b) - when(a))[0];
  return details.map((d) => (newest ? [...d.tests].reverse().find((t) => t.test_fingerprint === newest) : d.tests.at(-1)) ?? null);
}

/** Runs by test fingerprint: scores compare directly only within one group (ADR 0008). */
export function fingerprintGroups(runs: Compared[]): Map<string, string> {
  const letters = new Map<string, string>();
  const groupOf = new Map<string, string>();
  for (const run of runs) {
    if (!run.test) continue;
    const key = `${run.test.split ?? "test"}:${run.test.test_fingerprint ?? run.detail.name}`;
    if (!letters.has(key)) letters.set(key, String.fromCharCode(65 + letters.size));
    groupOf.set(run.detail.name, letters.get(key) as string);
  }
  return groupOf;
}

/** The highest value per group, so the best mark never crosses test sets. */
export function bestPerGroup(runs: Compared[], groups: Map<string, string>, value: (run: Compared) => number | null): Set<string> {
  const best = new Map<string, number>();
  for (const run of runs) {
    const v = value(run);
    const group = groups.get(run.detail.name);
    if (v === null || group === undefined) continue;
    best.set(group, Math.max(best.get(group) ?? -Infinity, v));
  }
  const winners = new Set<string>();
  const sizes = new Map<string, number>();
  for (const group of groups.values()) sizes.set(group, (sizes.get(group) ?? 0) + 1);
  for (const run of runs) {
    const v = value(run);
    const group = groups.get(run.detail.name);
    if (v !== null && group !== undefined && (sizes.get(group) ?? 0) > 1 && v === best.get(group)) winners.add(run.detail.name);
  }
  return winners;
}
