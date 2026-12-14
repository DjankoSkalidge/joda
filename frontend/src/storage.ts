// What the page keeps in this browser's localStorage. Storage may be missing or blocked (private
// browsing): then nothing is read, and a choice lasts until the page is loaded again.
//
// The keys predate this module and keep their names, so values saved before stay found:
// joda-prefer-windows, joda-annotate-on, joda-sort-on, joda-annotate-help-seen,
// joda.addToPool.<project path>, joda.sourceFolders:<project path>. New keys: "joda-" and kebab-case.
import { useEffect, useState } from "react";

/** The stored text, or null when there is none or storage cannot be read. */
export function readStored(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

/** Store `value` under `key`; null removes it. Blocked storage is ignored. */
export function writeStored(key: string, value: string | null): void {
  try {
    if (value === null) window.localStorage.removeItem(key);
    else window.localStorage.setItem(key, value);
  } catch {
    // Private browsing: the value lasts until the page is loaded again.
  }
}

/** The stored JSON value, or null when there is none or it does not parse. */
export function readStoredJson(key: string): unknown {
  const text = readStored(key);
  if (text === null) return null;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return null;
  }
}

export function writeStoredJson(key: string, value: unknown): void {
  writeStored(key, JSON.stringify(value));
}

/** Whether a storage event (another tab changed storage) may be about `key`. */
export function isStorageEventFor(event: StorageEvent, key: string): boolean {
  return event.key === null || event.key === key;
}

/**
 * A choice kept in this browser under `key` and followed across its tabs: `read` turns the stored
 * text into the value, `write` the value back into text (null removes it).
 */
export function useStored<T>(key: string, read: (stored: string | null) => T, write: (value: T) => string | null): [T, (value: T) => void] {
  const [value, setValue] = useState(() => read(readStored(key)));
  useEffect(() => {
    const follow = (event: StorageEvent) => {
      if (isStorageEventFor(event, key)) setValue(read(readStored(key)));
    };
    window.addEventListener("storage", follow);
    return () => window.removeEventListener("storage", follow);
    // `read` is a pure conversion, so only the key is followed, not each render's new function.
  }, [key]);
  const choose = (next: T) => {
    writeStored(key, write(next));
    setValue(next);
  };
  return [value, choose];
}

/** "Here" or "on a device", for a tool that can run on a phone or tablet (Annotate, Sort Boxes). */
export function useRemoteChoice(key: string): [boolean, (remote: boolean) => void] {
  return useStored(key, (stored) => stored === "device", (remote) => (remote ? "device" : "here"));
}
