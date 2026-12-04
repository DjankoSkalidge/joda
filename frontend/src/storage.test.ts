import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, test } from "vitest";
import { readStored, readStoredJson, useRemoteChoice, writeStored, writeStoredJson } from "./storage";

afterEach(() => window.localStorage.clear());

describe("storage", () => {
  test("text and JSON round-trip; null removes", () => {
    writeStored("jdas-test", "1");
    expect(readStored("jdas-test")).toBe("1");
    writeStored("jdas-test", null);
    expect(readStored("jdas-test")).toBeNull();
    writeStoredJson("jdas-json", { a: [1] });
    expect(readStoredJson("jdas-json")).toEqual({ a: [1] });
  });

  test("a value that does not parse reads as none", () => {
    writeStored("jdas-json", "{not json");
    expect(readStoredJson("jdas-json")).toBeNull();
  });

  test("a remote choice is kept as device or here, as before", () => {
    const { result } = renderHook(() => useRemoteChoice("jdas-annotate-on"));
    expect(result.current[0]).toBe(false);
    act(() => result.current[1](true));
    expect(result.current[0]).toBe(true);
    expect(readStored("jdas-annotate-on")).toBe("device");
  });

  test("another tab's change is followed", () => {
    const { result } = renderHook(() => useRemoteChoice("jdas-sort-on"));
    act(() => {
      window.localStorage.setItem("jdas-sort-on", "device");
      window.dispatchEvent(new StorageEvent("storage", { key: "jdas-sort-on" }));
    });
    expect(result.current[0]).toBe(true);
  });
});
