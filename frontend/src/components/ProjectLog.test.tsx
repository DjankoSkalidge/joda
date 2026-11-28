import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import type { Command, LogEvent, RunSummary } from "../api/client";
import { ProjectLog, logEntries } from "./ProjectLog";

function added(ended: string, written: number): LogEvent {
  return {
    event: "add-to-pool", started: ended, ended, command: null, annotated: null, negative: null, discarded: null,
    skipped: null, added_labels: [], checked_labels: null, source: "/photos/garden", wanted: written, written,
    seed: 1, error: null,
  };
}

function annotated(ended: string, count: number): LogEvent {
  return { ...added(ended, 0), event: "annotate", annotated: count, negative: 0, discarded: 0, skipped: 0, source: null,
           wanted: null, written: null, seed: null };
}

const run = { name: "001-yolo26m", state: "finished", date: "2026-11-03T10:00:00", ended: "2026-11-03T12:00:00",
              scores: null, note: null, error: null } as unknown as RunSummary;

const failedTest = { id: "c9", command: "test", started: "2026-11-04T09:00:00", ended: "2026-11-04T09:01:00",
                     exit_code: 1, run: null, marked: null } as unknown as Command;

const events = [added("2026-11-01T10:00:00", 50), annotated("2026-11-02T10:00:00", 40), annotated("2026-11-02T15:00:00", 8)];

describe("the Project log", () => {
  test("each entry goes on the stack of its step, the newest first", () => {
    const entries = logEntries([run], [failedTest], events);

    expect(entries.map((e) => [e.stack, e.state])).toEqual([
      ["models", "failed"], ["models", "done"], ["annotations", "done"], ["annotations", "done"], ["pool", "done"],
    ]);
  });

  test("a brick shows its line while the pointer is over it", async () => {
    const user = userEvent.setup();
    render(<ProjectLog runs={[run]} commands={[]} events={events} />);
    const bricks = screen.getAllByRole("button", { name: /^Annotations, / });

    expect(bricks).toHaveLength(2);
    const [, newer] = bricks as [HTMLElement, HTMLElement]; // the second brick up: the newer session
    expect(screen.queryByRole("tooltip")).toBeNull();
    await user.hover(newer);
    expect(screen.getByRole("tooltip")).toHaveTextContent("Annotated 8 pictures");
  });

  test("a clicked brick keeps its line under the hive, where a command's output can be opened", async () => {
    const user = userEvent.setup();
    render(<ProjectLog runs={[]} commands={[failedTest]} events={[]} />);

    await user.click(screen.getByRole("button", { name: /^Models, / }));

    expect(screen.getByRole("button", { name: /^Models, / })).toHaveAttribute("aria-pressed", "true");
    const kept = screen.getByRole("button", { name: "Close this line" }).parentElement!;
    expect(within(kept).getByRole("button", { name: "Tested again on the current Test reserve" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Close this line" }));
    expect(screen.queryByRole("button", { name: "Close this line" })).toBeNull();
  });

  test("the bricks can be shown as the list they stand for", async () => {
    const user = userEvent.setup();
    render(<ProjectLog runs={[run]} commands={[]} events={events} />);

    await user.click(screen.getByRole("button", { name: "List" }));

    const lines = screen.getAllByRole("listitem").map((li) => li.textContent);
    expect(lines[0]).toContain("Trained 001-yolo26m");
    expect(lines.at(-1)).toContain("Added 50 pictures to the Pool");
    expect(screen.queryAllByRole("button", { name: /^Pool, / })).toHaveLength(0);
  });
});
