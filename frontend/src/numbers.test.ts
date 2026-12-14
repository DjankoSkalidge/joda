import { describe, expect, test } from "vitest";
import type { PoolSummary, RunSummary } from "./api/client";
import { busyRun, count, exportedRuns, floatOrNull, formatDuration, formatPercent, formatScore, formatTook, intOrNull, listOf, plannedEpochs, poolBusy } from "./numbers";

describe("form fields", () => {
  test("an empty field is null, so the command keeps its default", () => {
    expect(intOrNull("")).toBeNull();
    expect(intOrNull("   ")).toBeNull();
    expect(floatOrNull("")).toBeNull();
  });

  test("numbers are read as typed, around spaces", () => {
    expect(intOrNull(" 42 ")).toBe(42);
    expect(floatOrNull("0.25")).toBe(0.25);
    expect(intOrNull("0")).toBe(0); // 0 is a value, not empty
  });

  test("lists split on commas and lines, without empty entries", () => {
    expect(listOf("IMG_*, car.png\nscreens*,,  ")).toEqual(["IMG_*", "car.png", "screens*"]);
    expect(listOf("")).toEqual([]);
  });
});

describe("shown numbers", () => {
  test("a share is a whole percent, never rounded to 0% or 100% when it is not", () => {
    expect(formatPercent(0.5)).toBe("50%");
    expect(formatPercent(0.004)).toBe("<1%");
    expect(formatPercent(0.996)).toBe(">99%");
    expect(formatPercent(0)).toBe("0%");
    expect(formatPercent(1)).toBe("100%");
  });

  test("a score has three decimals, and a missing one a dash", () => {
    expect(formatScore(0.51234)).toBe("0.512");
    expect(formatScore(null)).toBe("–");
    expect(formatScore(undefined)).toBe("–");
  });

  test("a duration is minutes, or hours and minutes", () => {
    expect(formatDuration("2026-11-26T10:00:00Z", "2026-11-26T10:42:00Z")).toBe("42 min");
    expect(formatDuration("2026-11-26T10:00:00Z", "2026-11-26T12:05:00Z")).toBe("2 h 5 min");
    expect(formatDuration("2026-11-26T10:00:00Z", "2026-11-26T09:00:00Z")).toBe(""); // ends before it starts
    expect(formatDuration(null, null)).toBe("");
  });
});

describe("words", () => {
  test("a count takes its noun, one or many", () => {
    expect(count(1, "image")).toBe("1 image");
    expect(count(0, "image")).toBe("0 images");
    expect(count(1204, "Box", "Boxes")).toBe("1,204 Boxes");
  });

  test("a duration still running says so", () => {
    expect(formatTook("2026-01-01T10:00:00Z", "2026-01-01T10:30:00Z")).toBe("30 min");
    expect(formatTook(new Date(Date.now() - 5 * 60000).toISOString(), null)).toBe("5 min so far");
    expect(formatTook(null, null)).toBe("");
  });
});

const summary = (name: string, more: Partial<RunSummary> = {}) =>
  ({ name, state: "finished", testing: false, quantizing: false, onnx: false, ...more }) as RunSummary;

describe("runs", () => {
  test("the runs with an export, newest first", () => {
    const runs = [summary("001", { onnx: true }), summary("002"), summary("003", { onnx: true })];
    expect(exportedRuns(runs).map((r) => r.name)).toEqual(["003", "001"]);
  });

  test("the run using the GPU, and what it does", () => {
    expect(busyRun([summary("001")])).toBeNull();
    expect(busyRun([summary("001", { state: "running" })])?.doing).toBe("training");
    expect(busyRun([summary("001", { testing: true })])?.doing).toBe("testing");
    expect(busyRun([summary("001", { testing: true, quantizing: true })])?.doing).toBe("quantizing");
  });

  test("planned epochs come from the settings when they say", () => {
    expect(plannedEpochs({ settings: { epochs: 150 } })).toBe(150);
    expect(plannedEpochs({ settings: {} })).toBeNull();
    expect(plannedEpochs(undefined)).toBeNull();
  });
});

describe("the Pool", () => {
  test("is busy while another command holds it, named when known", () => {
    expect(poolBusy(undefined)).toBeNull();
    expect(poolBusy({ open_in: null } as unknown as PoolSummary)).toBeNull();
    expect(poolBusy({ open_in: { command: "joda annotate cats" } } as unknown as PoolSummary)).toBe("The Pool is open in joda annotate cats");
    expect(poolBusy({ open_in: { command: null } } as unknown as PoolSummary)).toBe("The Pool is open in another joda command");
  });
});
