import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { PoolSummary } from "../api/client";
import { config, sortingState } from "../test/fixtures";
import { answer, bodyOf } from "../test/fakeApi";
import { newLabels, SortBoxesDialog, splitProblem, LabelSplitDialog } from "./LabelSplitDialog";

const LABELS = ["cat", "hand", "dog"];

describe("Split Label's checks (ADR 0046)", () => {
  it("takes 2 to 6 new names", () => {
    expect(splitProblem("hand", ["left"], LABELS, 2, 6)).toMatch(/at least 2/);
    expect(splitProblem("hand", ["a", "b", "c", "d", "e", "f", "g"], LABELS, 2, 6)).toMatch(/At most 6/);
    expect(splitProblem("hand", ["left", "right"], LABELS, 2, 6)).toBeNull();
  });

  it("refuses the old name, a Label of the set, and a name twice", () => {
    expect(splitProblem("hand", ["hand", "glove"], LABELS, 2, 6)).toMatch(/being split/);
    expect(splitProblem("hand", ["cat", "glove"], LABELS, 2, 6)).toMatch(/Already in the Label set: cat/);
    expect(splitProblem("hand", ["left", "left"], LABELS, 2, 6)).toMatch(/twice/);
    expect(splitProblem("hand", ["a,b", "c"], LABELS, 2, 6)).toMatch(/commas/);
  });

  it("leaves the empty fields out", () => {
    expect(newLabels([" left ", "", "  ", "right"])).toEqual(["left", "right"]);
  });
});

const SPLIT = "/api/commands/split-label";
const SORTING = sortingState();
const POOL = {
  labels: LABELS,
  open_in: null,
  label_counts: [
    { label: "cat", boxes: 4, images: 4, checked: 4, to_check: 0 },
    { label: "hand", boxes: 12, images: 6, checked: 6, to_check: 0 },
    { label: "dog", boxes: 0, images: 0, checked: 6, to_check: 0 },
  ],
  label_split: null,
} as unknown as PoolSummary;

afterEach(() => {
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("the Split Label dialog", () => {
  it("offers the Labels with Boxes, and opens Sort Boxes over this page with the new names", async () => {
    answer((r) => (r.method === "POST" && r.path === "/api/label-split" ? { status: 201, body: SORTING } : undefined));
    const onOpened = vi.fn();
    const onStarted = vi.fn();
    render(<LabelSplitDialog open pool={POOL} config={config} onClose={vi.fn()} onOpened={onOpened} onStarted={onStarted} />);
    const user = userEvent.setup();

    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual(["cat — 4 Boxes", "hand — 12 Boxes"]);
    await user.selectOptions(screen.getByLabelText("Label to split"), "hand");
    await user.type(screen.getByLabelText("New Label 1"), "left_hand");
    await user.type(screen.getByLabelText("New Label 2"), "right_hand");
    await user.click(screen.getByRole("button", { name: "Start sorting" }));

    expect(bodyOf("POST", "/api/label-split")).toEqual({ action: "start", label: "hand", into: ["left_hand", "right_hand"] });
    expect(onOpened).toHaveBeenCalledWith(SORTING);
    expect(onStarted).not.toHaveBeenCalled();
  });

  it("starts split-label --remote to sort on a phone or tablet", async () => {
    answer((r) => (r.method === "POST" && r.path === SPLIT ? { status: 202, body: { id: "c7" } } : undefined));
    const onStarted = vi.fn();
    render(<LabelSplitDialog open pool={POOL} config={config} onClose={vi.fn()} onOpened={vi.fn()} onStarted={onStarted} />);
    const user = userEvent.setup();
    await user.type(screen.getByLabelText("New Label 1"), "big");
    await user.type(screen.getByLabelText("New Label 2"), "small");
    await user.click(screen.getByRole("switch"));
    await user.click(screen.getByRole("button", { name: "Start sorting" }));

    expect(bodyOf("POST", SPLIT)).toEqual({ action: "start", label: "cat", into: ["big", "small"], remote: true });
    expect(onStarted).toHaveBeenCalledWith("c7");
  });

  it("cannot start with a name the Label set has", async () => {
    render(<LabelSplitDialog open pool={POOL} config={config} onClose={vi.fn()} onOpened={vi.fn()} onStarted={vi.fn()} />);
    const user = userEvent.setup();
    await user.type(screen.getByLabelText("New Label 1"), "dog");
    await user.type(screen.getByLabelText("New Label 2"), "x");

    expect(screen.getByRole("button", { name: "Start sorting" })).toBeDisabled();
    expect(screen.getByRole("alert")).toHaveTextContent("Already in the Label set: dog");
  });
});

describe("the Sort Boxes dialog", () => {
  const splitting = { ...POOL, label_split: { old: "hand", new: ["left", "right"], boxes_left: 5, images_left: 3 } } as PoolSummary;

  it("cancels only once asked twice", async () => {
    answer((r) => (r.method === "POST" && r.path === SPLIT ? { status: 202, body: { id: "c8" } } : undefined));
    const onCancelled = vi.fn();
    render(<SortBoxesDialog open pool={splitting} onClose={vi.fn()} onOpened={vi.fn()} onStarted={vi.fn()} onCancelled={onCancelled} />);
    const user = userEvent.setup();
    expect(screen.getByText(/5 Boxes left to sort/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Cancel the Label split…" }));
    await user.click(screen.getByRole("button", { name: "Cancel the Label split" }));

    expect(bodyOf("POST", SPLIT)).toEqual({ action: "cancel", into: [], remote: false });
    expect(onCancelled).toHaveBeenCalledWith("c8");
  });

  it("continues over this page", async () => {
    answer((r) => (r.method === "POST" && r.path === "/api/label-split" ? { status: 201, body: SORTING } : undefined));
    const onOpened = vi.fn();
    render(<SortBoxesDialog open pool={splitting} onClose={vi.fn()} onOpened={onOpened} onStarted={vi.fn()} onCancelled={vi.fn()} />);

    await userEvent.setup().click(screen.getByRole("button", { name: "Continue sorting" }));

    expect(bodyOf("POST", "/api/label-split")).toEqual({ action: "continue", into: [] });
    expect(onOpened).toHaveBeenCalledWith(SORTING);
  });
});
