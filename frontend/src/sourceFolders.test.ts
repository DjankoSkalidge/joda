import { describe, expect, test } from "vitest";
import type { SourceFolder } from "./api/client";
import { ancestors, isLeftOut, leftOutByNewestRun, loadDraft, saveDraft, stillListed, withoutFolders } from "./sourceFolders";

function folder(path: string, parent: string | null, left_out = false): SourceFolder {
  return { path, parent, left_out, name: path.split("/").at(-1) ?? path, images: 10, annotated: 5 };
}

// /photos holds 2023 and 2024; 2023 holds trip; by-hand stands alone.
const folders = [
  folder("/photos", null),
  folder("/photos/2023", "/photos", true),
  folder("/photos/2023/trip", "/photos/2023"),
  folder("/photos/2024", "/photos"),
  folder("by-hand", null),
];
const at = (path: string) => folders.find((f) => f.path === path) as SourceFolder;

describe("Source folders (ADR 0028)", () => {
  test("the switches start from what the newest run left out", () => {
    expect(leftOutByNewestRun(folders)).toEqual(["/photos/2023"]);
  });

  test("a folder's ancestors are the listed folders it lies in, nearest first", () => {
    expect(ancestors(at("/photos/2023/trip"), folders).map((f) => f.path)).toEqual(["/photos/2023", "/photos"]);
    expect(ancestors(at("by-hand"), folders)).toEqual([]);
  });

  test("switching a folder off leaves out everything in it", () => {
    expect(isLeftOut(at("/photos/2023/trip"), folders, ["/photos/2023"])).toBe(true);
    expect(isLeftOut(at("/photos/2024"), folders, ["/photos/2023"])).toBe(false);
  });

  test("a Train request names only the outermost folders switched off, or null for none", () => {
    expect(withoutFolders(folders, ["/photos/2023", "/photos/2023/trip", "by-hand"])).toEqual(["/photos/2023", "by-hand"]);
    expect(withoutFolders(folders, [])).toBeNull();
  });

  test("switches for folders no longer listed are dropped", () => {
    expect(stillListed(["/photos/2023", "/gone"], folders)).toEqual(["/photos/2023"]);
  });

  test("a draft is kept per Project in this browser, and anything else there is ignored", () => {
    saveDraft({ project: "/p/cats", basedOn: "003-yolo26m", off: ["by-hand"] });
    expect(loadDraft("/p/cats")).toEqual({ project: "/p/cats", basedOn: "003-yolo26m", off: ["by-hand"] });
    expect(loadDraft("/p/dogs")).toBeNull();
    localStorage.setItem("joda.sourceFolders:/p/broken", '{"off": "not a list"}');
    expect(loadDraft("/p/broken")).toBeNull();
  });
});
