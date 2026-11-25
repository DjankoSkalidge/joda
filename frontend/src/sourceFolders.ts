// Switching Source folders off for the next Training run (ADR 0028). The page keeps the switches;
// they start from the newest run's choice (`left_out`), changes are kept in this browser as a Draft
// until a newer run from the Pool appears, and nothing is written to the Project.
import type { SourceFolder } from "./api/client";

/** The folders the newest run from the Pool left out: where the switches start. */
export function leftOutByNewestRun(folders: SourceFolder[]): string[] {
  return folders.filter((folder) => folder.left_out).map((folder) => folder.path);
}

/** The listed folders a folder lies in, nearest first. */
export function ancestors(folder: SourceFolder, folders: SourceFolder[]): SourceFolder[] {
  const byPath = new Map(folders.map((f) => [f.path, f]));
  const found: SourceFolder[] = [];
  for (let parent = folder.parent; parent; parent = byPath.get(parent)?.parent ?? null) {
    const listed = byPath.get(parent);
    if (!listed) break;
    found.push(listed);
  }
  return found;
}

/** Whether a folder is left out: switched off itself, or lying in a folder that is. */
export function isLeftOut(folder: SourceFolder, folders: SourceFolder[], off: string[]): boolean {
  return off.includes(folder.path) || ancestors(folder, folders).some((a) => off.includes(a.path));
}

/** What a Train request sends: the switched-off folders not inside another one; null for none. */
export function withoutFolders(folders: SourceFolder[], off: string[]): string[] | null {
  const top = folders.filter((f) => off.includes(f.path) && !ancestors(f, folders).some((a) => off.includes(a.path)));
  return top.length > 0 ? top.map((f) => f.path) : null;
}

/** Switches changed on this page, kept in this browser until a newer run from the Pool appears. */
export type Draft = { project: string; basedOn: string | null; off: string[] };

const storageKey = (project: string) => `jdas.sourceFolders:${project}`;

/** The draft saved for a Project in this browser, if any; storage may be missing or blocked. */
export function loadDraft(project: string): Draft | null {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(storageKey(project)) ?? "null");
    if (typeof value !== "object" || value === null) return null;
    const { basedOn, off } = value as { basedOn?: unknown; off?: unknown };
    if ((basedOn === null || typeof basedOn === "string") && Array.isArray(off) && off.every((p) => typeof p === "string")) {
      return { project, basedOn, off };
    }
  } catch {
    // no storage, or not our value: start from the newest run's choice
  }
  return null;
}

export function saveDraft(draft: Draft): void {
  try {
    localStorage.setItem(storageKey(draft.project), JSON.stringify({ basedOn: draft.basedOn, off: draft.off }));
  } catch {
    // the switches still work on this page; they just will not survive a reload
  }
}

export function forgetDraft(project: string): void {
  try {
    localStorage.removeItem(storageKey(project));
  } catch {
    // nothing saved, then
  }
}

/** Whether a storage event is about this Project's draft (another tab changed it). */
export function isDraftEvent(event: StorageEvent, project: string): boolean {
  return event.key === null || event.key === storageKey(project);
}

/** The folders of `off` still in the list; the list changes as the Pool grows. */
export function stillListed(off: string[], folders: SourceFolder[]): string[] {
  return off.filter((path) => folders.some((folder) => folder.path === path));
}

export function sameFolders(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((path) => b.includes(path));
}
