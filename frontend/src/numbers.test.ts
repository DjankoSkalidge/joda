import { describe, expect, test } from "vitest";
import { floatOrNull, formatDuration, formatPercent, formatScore, intOrNull, listOf } from "./numbers";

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
