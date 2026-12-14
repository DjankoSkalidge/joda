// "Prefer Tk windows" (ADR 0047): annotate, inspect and Sort Boxes open in their Tkinter window on
// this computer, as `joda` commands, instead of over the Dashboard. A preference of whoever sits at
// this browser, so it is kept here, not in the Project; it applies only while windows can open.
import { createContext, useCallback, useContext } from "react";
import {
  api, started, type AnnotateRequest, type AnnotateState, type Command, type InspectionState, type InspectRequest,
  type SortState, type Started,
} from "./api/client";
import { useStored } from "./storage";

/** The preference, kept in this browser and followed across its tabs. */
export function usePreferWindows(): [boolean, (on: boolean) => void] {
  return useStored("joda-prefer-windows", (stored) => stored === "1", (on) => (on ? "1" : null));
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
 * as a `joda` command (`window`). Both are refused at once as the command would be.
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

const TOOLS: Record<string, string> = { annotate: "Annotate", inspect: "Inspect", "sort-boxes": "Sort Boxes" };

/** A command that opened a tool's window here (not on a device). */
export function isWindowCommand(command: Command): boolean {
  return command.command in TOOLS && !command.args.includes("--remote");
}

export function toolName(command: Command): string {
  return TOOLS[command.command] ?? command.command;
}

/**
 * Open a tool on this computer as the page prefers: its view's state, to show over the Dashboard; or,
 * with windows preferred, null once its window has started (WindowsContext has been told).
 */
function useOpenTool<Body, State>(
  view: (body: Body) => Answer<State>,
  asWindow: (body: Body) => Answer<Command>,
): (body: Body) => Promise<Started<State | null>> {
  const { inWindow, onWindow } = useWindows();
  return useCallback(async (body: Body) => {
    const result = await openHere(inWindow, () => view(body), () => asWindow(body));
    if (!result.ok) return result;
    if ("window" in result.data) {
      onWindow(result.data.window);
      return { ok: true, data: null };
    }
    return { ok: true, data: result.data.view };
  }, [inWindow, onWindow, view, asWindow]);
}

/** Annotate here: over the Dashboard (ADR 0047), or in annotate's window. */
export type AnnotateBody = Omit<AnnotateRequest, "remote">;
const annotateView = (body: AnnotateBody) => api.POST("/api/annotate", { body });
const annotateWindow = (body: AnnotateBody) => api.POST("/api/commands/annotate", { body: { ...body, remote: false } });
export function useOpenAnnotate(): (body: AnnotateBody) => Promise<Started<AnnotateState | null>> {
  return useOpenTool(annotateView, annotateWindow);
}

/** Annotate just these images again: Marked ones, or those with outlying Boxes. */
export function redoBody(images: string[]): AnnotateBody {
  return { add_labels: [], redo: images, only_labels: [] };
}

/** Inspect: over the Dashboard (ADR 0041), or in inspect's window. */
const inspectView = (body: InspectRequest) => api.POST("/api/inspections", { body });
const inspectWindow = (body: InspectRequest) => api.POST("/api/commands/inspect", { body });
export function useOpenInspect(): (body: InspectRequest) => Promise<Started<InspectionState | null>> {
  return useOpenTool(inspectView, inspectWindow);
}

/** Sort Boxes here (ADR 0050): over the Dashboard, or in sort-boxes' window. */
type SortBody = { label: string; attribute: string };
const sortView = (body: SortBody) => api.POST("/api/sort-boxes", { body });
const sortWindow = (body: SortBody) => api.POST("/api/commands/sort-boxes", { body: { ...body, remote: false } });
export function useOpenSort(): (body: SortBody) => Promise<Started<SortState | null>> {
  return useOpenTool(sortView, sortWindow);
}
