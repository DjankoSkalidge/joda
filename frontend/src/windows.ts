// "Prefer Tk windows" (ADR 0047): annotate, inspect and Sort Boxes open in their Tkinter window on
// this computer, as `jdas` commands, instead of over the Dashboard. A preference of whoever sits at
// this browser, so it is kept here, not in the Project; it applies only while windows can open.
import { createContext, useContext, useEffect, useState } from "react";
import { started, type Command, type Started } from "./api/client";

const PREFER_WINDOWS = "jdas-prefer-windows";

function loadPreferWindows(): boolean {
  try {
    return window.localStorage.getItem(PREFER_WINDOWS) === "1";
  } catch {
    return false;
  }
}

function savePreferWindows(on: boolean) {
  try {
    if (on) window.localStorage.setItem(PREFER_WINDOWS, "1");
    else window.localStorage.removeItem(PREFER_WINDOWS);
  } catch {
    // Private browsing: the choice lasts until the page is loaded again.
  }
}

/** The preference, kept in this browser and followed across its tabs. */
export function usePreferWindows(): [boolean, (on: boolean) => void] {
  const [prefer, setPrefer] = useState(loadPreferWindows);
  useEffect(() => {
    const follow = (event: StorageEvent) => {
      if (event.key === PREFER_WINDOWS || event.key === null) setPrefer(loadPreferWindows());
    };
    window.addEventListener("storage", follow);
    return () => window.removeEventListener("storage", follow);
  }, []);
  const choose = (on: boolean) => {
    savePreferWindows(on);
    setPrefer(on);
  };
  return [prefer, choose];
}

/** Whether the tools open in their window now, and what to call once one has started. */
export type Windows = { inWindow: boolean; onWindow: (id: string) => void };

export const WindowsContext = createContext<Windows>({ inWindow: false, onWindow: () => undefined });

export function useWindows(): Windows {
  return useContext(WindowsContext);
}

type Answer<T> = Promise<{ data?: T; error?: unknown; response: Response }>;

/**
 * Open a tool on this computer: over the Dashboard (`view`), or, with windows preferred, its window
 * as a `jdas` command (`window`). Both are refused at once as the command would be.
 */
export async function openHere<T>(
  inWindow: boolean,
  view: () => Answer<T>,
  window: () => Answer<Command>,
): Promise<Started<{ view: T } | { window: string }>> {
  if (inWindow) {
    const result = await started(window());
    return result.ok ? { ok: true, data: { window: result.data.id } } : result;
  }
  const result = await started(view());
  return result.ok ? { ok: true, data: { view: result.data } } : result;
}

const TOOLS: Record<string, string> = { annotate: "Annotate", inspect: "Inspect", "split-label": "Sort Boxes" };

/** A command that opened a tool's window here (not on a device, not a cancel). */
export function isWindowCommand(command: Command): boolean {
  return command.command in TOOLS && !command.args.includes("--remote") && !command.args.includes("--cancel");
}

export function toolName(command: Command): string {
  return TOOLS[command.command] ?? command.command;
}
