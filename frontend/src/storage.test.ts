import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, test } from "vitest";
import { readStored, readStoredJson, useRemoteChoice, writeStored, writeStoredJson } from "./storage";

afterEach(() => window.localStorage.clear());

describe("storage", () => {
  test("text and JSON round-trip; null removes", () => {
    writeStored("joda-test", "1");
    expect(readStored("joda-test")).toBe("1");
    writeStored("joda-test", null);
    expect(readStored("joda-test")).toBeNull();
    writeStoredJson("joda-json", { a: [1] });
    expect(readStoredJson("joda-json")).toEqual({ a: [1] });
  });

  test("a value that does not parse reads as none", () => {
    writeStored("joda-json", "{not json");
    expect(readStoredJson("joda-json")).toBeNull();
  });

  test("a remote choice is kept as device or here, as before", () => {
    const { result } = renderHook(() => useRemoteChoice("joda-annotate-on"));
    expect(result.current[0]).toBe(false);
    act(() => result.current[1](true));
    expect(result.current[0]).toBe(true);
    expect(readStored("joda-annotate-on")).toBe("device");
  });

  test("another tab's change is followed", () => {
    const { result } = renderHook(() => useRemoteChoice("joda-sort-on"));
    act(() => {
      window.localStorage.setItem("joda-sort-on", "device");
      window.dispatchEvent(new StorageEvent("storage", { key: "joda-sort-on" }));
    });
    expect(result.current[0]).toBe(true);
  });
});
