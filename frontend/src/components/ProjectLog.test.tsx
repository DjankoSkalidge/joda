import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import type { Command, LogEvent } from "../api/client";
import { ProjectLog, logEntries } from "./ProjectLog";

function added(ended: string, written: number): LogEvent {
  return {
    event: "add-to-pool", started: ended, ended, command: null, dashboard: false, annotated: null, background: null, discarded: null,
    skipped: null, added_labels: [], checked_labels: null, source: "/photos/garden", wanted: written, written,
    seed: 1, error: null, draw: null, into: null, out_of: null, run: null, family: null, model: null, note: null,
    state: null, stopped_during: null, split: null, map50_95: null, trained: null,
  };
}

function annotated(ended: string, count: number): LogEvent {
  return { ...added(ended, 0), event: "annotate", annotated: count, background: 0, discarded: 0, skipped: 0, source: null,
           wanted: null, written: null, seed: null };
}

function nothing(event: LogEvent["event"], started: string, ended: string | null): LogEvent {
  return { ...added(started, 0), event, started, ended, source: null, wanted: null, written: null, seed: null };
}

const run: LogEvent = { ...nothing("train", "2026-11-03T10:00:00", "2026-11-03T12:00:00"), run: "001-yolo26m",
                        family: "yolo", model: "yolo26m.pt", state: "finished", split: "test", map50_95: 0.612 };

const failedTest = { id: "c9", command: "test", started: "2026-11-04T09:00:00", ended: "2026-11-04T09:01:00",
                     exit_code: 1, run: null, marked: null } as unknown as Command;

const events = [added("2026-11-01T10:00:00", 50), annotated("2026-11-02T10:00:00", 40), annotated("2026-11-02T15:00:00", 8)];

describe("the Project log", () => {
  test("each entry goes on the stack of its step, the newest first", () => {
    const entries = logEntries([failedTest], [run, ...events]);

    expect(entries.map((e) => [e.stack, e.state])).toEqual([
      ["models", "failed"], ["models", "done"], ["annotations", "done"], ["annotations", "done"], ["pool", "done"],
    ]);
  });

  test("a brick shows its line while the pointer is over it", async () => {
    const user = userEvent.setup();
    render(<ProjectLog commands={[]} events={[run, ...events]} />);
    const bricks = screen.getAllByRole("button", { name: /^Annotations, / });

    expect(bricks).toHaveLength(2);
    const [, newer] = bricks as [HTMLElement, HTMLElement]; // the second brick up: the newer session
    expect(screen.queryByRole("tooltip")).toBeNull();
    await user.hover(newer);
    expect(screen.getByRole("tooltip")).toHaveTextContent("Annotated 8 pictures");
  });

  test("a clicked brick keeps its line under the hive, where a command's output can be opened", async () => {
    const user = userEvent.setup();
    render(<ProjectLog commands={[failedTest]} events={[]} />);

    await user.click(screen.getByRole("button", { name: /^Models, / }));

    expect(screen.getByRole("button", { name: /^Models, / })).toHaveAttribute("aria-pressed", "true");
    const kept = screen.getByRole("button", { name: "Close this line" }).parentElement!;
    expect(within(kept).getByRole("button", { name: "Tested again on the current Test reserve" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Close this line" }));
    expect(screen.queryByRole("button", { name: "Close this line" })).toBeNull();
  });

  test("the bricks can be shown as the list they stand for", async () => {
    const user = userEvent.setup();
    render(<ProjectLog commands={[]} events={[run, ...events]} />);

    await user.click(screen.getByRole("button", { name: "List" }));

    const lines = screen.getAllByRole("listitem").map((li) => li.textContent);
    expect(lines[0]).toContain("Trained 001-yolo26m · mAP50-95");
    expect(lines.at(-1)).toContain("Added 50 pictures to the Pool");
    expect(screen.queryAllByRole("button", { name: /^Pool, / })).toHaveLength(0);
  });

  test("a Reshuffle goes on the Pool stack and a deleted run on the Models stack (ADR 0038)", async () => {
    const user = userEvent.setup();
    const reshuffled = { ...nothing("reshuffle", "2026-11-05T10:00:00", "2026-11-05T10:00:01"), draw: 2, into: 10,
                         out_of: 9 };
    const deleted = { ...nothing("delete-run", "2026-11-06T10:00:00", "2026-11-06T10:00:00"), run: "001-yolo26m",
                      model: "yolo26m.pt", trained: "2026-11-03T10:00:00", state: "finished" as const, map50_95: 0.612 };

    expect(logEntries([], [run, reshuffled, deleted]).map((e) => e.stack)).toEqual(["models", "pool", "models"]);
    render(<ProjectLog commands={[]} events={[run, reshuffled, deleted]} />);
    await user.click(screen.getByRole("button", { name: "List" }));

    const lines = screen.getAllByRole("listitem").map((li) => li.textContent);
    expect(lines[0]).toContain("Deleted the Training run 001-yolo26m");
    expect(lines[0]).toContain("yolo26m.pt");
    expect(lines[1]).toContain("Reshuffled the Test reserve: Reserve draw 2 · 10 in, 9 out");
    expect(lines[2]).toContain("Trained 001-yolo26m");
  });

  test("a run that is running is a running brick, and one that crashed a failed brick", () => {
    const running = { ...run, ended: null, state: "running" as const, map50_95: null };
    const crashed = { ...run, run: "002-yolo26m", ended: null, state: "crashed" as const, map50_95: null };

    expect(logEntries([], [running, crashed]).map((e) => e.state).sort()).toEqual(["failed", "running"]);
  });

  test("a Reshuffle this server started that ended well is shown once, from the log", () => {
    const reshuffle = { ...failedTest, id: "c10", command: "reshuffle", exit_code: 0 } as Command;
    const reshuffled = nothing("reshuffle", "2026-11-04T09:00:00", "2026-11-04T09:01:00");

    expect(logEntries([reshuffle], [reshuffled])).toHaveLength(1);
  });
});
