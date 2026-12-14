import { describe, expect, test as it } from "vitest";
import type { RunDetail } from "./api/client";
import { behindTheReserve, bestPerGroup, fingerprintGroups, pickTests, type Compared } from "./compare";
import { run, test } from "./test/fixtures";

describe("which test each compared run is scored on (ADR 0023)", () => {
  it("runs are compared on the newest test set they all have a test on", () => {
    const a = run("001", [test("fp1", "2026-11-01"), test("fp2", "2026-11-20")]);
    const b = run("002", [test("fp1", "2026-11-02")]);
    expect(pickTests([a, b]).map((t) => t?.test_fingerprint)).toEqual(["fp1", "fp1"]);
  });

  it("of several shared test sets, the newest wins", () => {
    const a = run("001", [test("fp1", "2026-11-01"), test("fp2", "2026-11-20")]);
    const b = run("002", [test("fp1", "2026-11-02"), test("fp2", "2026-11-21")]);
    expect(pickTests([a, b]).map((t) => t?.test_fingerprint)).toEqual(["fp2", "fp2"]);
  });

  it("a run tested twice on the shared set is scored on its later test", () => {
    const a = run("001", [test("fp1", "2026-11-01", 0.4), test("fp1", "2026-11-10", 0.6)]);
    const b = run("002", [test("fp1", "2026-11-02")]);
    expect(pickTests([a, b])[0]?.scores.map50_95).toBe(0.6);
  });

  it("with no shared test set, each run's newest test is used", () => {
    const a = run("001", [test("fp1", "2026-11-01"), test("fp2", "2026-11-20")]);
    const b = run("002", [test("fp3", "2026-11-02")]);
    expect(pickTests([a, b]).map((t) => t?.test_fingerprint)).toEqual(["fp2", "fp3"]);
  });

  it("a run never tested has no test", () => {
    const [tested, untested] = pickTests([run("001", [test("fp1", "2026-11-01")]), run("002", [])]);
    expect(tested?.test_fingerprint).toBe("fp1");
    expect(untested).toBeNull();
  });
});

describe("which score is marked best (ADR 0008)", () => {
  const compared = (name: string, fingerprint: string | null, map50_95: number, split = "test"): Compared => ({
    detail: run(name, []),
    color: "",
    test: fingerprint === "untested" ? null : test(fingerprint, "2026-11-01", map50_95, split),
  });
  const value = (r: Compared) => r.test?.scores.map50_95 ?? null;

  it("runs on one test set share a group; runs on another get the next letter", () => {
    const runs = [compared("001", "fp1", 0.5), compared("002", "fp2", 0.6), compared("003", "fp1", 0.4)];
    expect([...fingerprintGroups(runs)]).toEqual([["001", "A"], ["002", "B"], ["003", "A"]]);
  });

  it("a val score is never grouped with a test score of the same fingerprint", () => {
    const runs = [compared("001", "fp1", 0.5), compared("002", "fp1", 0.6, "val")];
    expect(new Set(fingerprintGroups(runs).values()).size).toBe(2);
  });

  it("the best mark goes to the highest score in each group, never across test sets", () => {
    const runs = [compared("001", "fp1", 0.5), compared("002", "fp1", 0.7), compared("003", "fp2", 0.9)];
    expect(bestPerGroup(runs, fingerprintGroups(runs), value)).toEqual(new Set(["002"]));
  });

  it("a run alone in its group, or untested, is never marked best", () => {
    const runs = [compared("001", "fp1", 0.5), compared("002", "untested", 0)];
    expect(bestPerGroup(runs, fingerprintGroups(runs), value).size).toBe(0);
  });

  it("a tie marks every run with the best score", () => {
    const runs = [compared("001", "fp1", 0.5), compared("002", "fp1", 0.5)];
    expect(bestPerGroup(runs, fingerprintGroups(runs), value)).toEqual(new Set(["001", "002"]));
  });
});

describe("which runs joda test may score again (ADR 0023, 0035)", () => {
  const behindRun = (name: string, earlier_draw: boolean) =>
    ({ ...run(name, [test("old", "2026-11-20T10:00:00")]), current_fingerprint: "now", earlier_draw }) as RunDetail;
  const compared = (detail: RunDetail): Compared => ({ detail, color: "#000", test: detail.tests.at(-1) ?? null });

  it("a run tested on an older Test reserve is behind it", () => {
    expect(behindTheReserve([compared(behindRun("001", false))]).map((r) => r.detail.name)).toEqual(["001"]);
  });

  it("a run from an earlier Reserve draw is never offered: it trained on some of today's test images", () => {
    expect(behindTheReserve([compared(behindRun("001", true)), compared(behindRun("002", false))]).map((r) => r.detail.name))
      .toEqual(["002"]);
  });
});
