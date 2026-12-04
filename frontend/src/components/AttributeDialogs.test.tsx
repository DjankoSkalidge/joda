import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { AttributeCount, PoolSummary } from "../api/client";
import { config, sortingState } from "../test/fixtures";
import { answer, bodyOf, requests } from "../test/fakeApi";
import { attributeProblem, namesOf, toSort } from "../attributes";
import { AddAttributeDialog, EditAttributeDialog, SortBoxesDialog } from "./AttributeDialogs";

const ORIENTATION: AttributeCount = {
  name: "orientation", unset: 3,
  choices: [{ choice: "left", boxes: 5 }, { choice: "right", boxes: 4 }],
};
const POOL = {
  labels: ["cat", "hand", "dog"],
  open_in: null,
  label_counts: [
    { label: "cat", boxes: 4, images: 4, checked: 4, to_check: 0, attributes: [] },
    { label: "hand", boxes: 12, images: 6, checked: 6, to_check: 0, attributes: [ORIENTATION] },
    { label: "dog", boxes: 0, images: 0, checked: 6, to_check: 0, attributes: [] },
  ],
} as unknown as PoolSummary;
const SORTING = sortingState();

afterEach(() => {
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("Add Attribute's checks (ADR 0050)", () => {
  it("takes a new name and 2 to 6 different Choices", () => {
    expect(attributeProblem("hand", "", ["a", "b"], [], 2, 6)).toMatch(/Name the Attribute/);
    expect(attributeProblem("hand", "orientation", ["a", "b"], ["orientation"], 2, 6)).toMatch(/already/);
    expect(attributeProblem("hand", "size", ["big"], [], 2, 6)).toMatch(/at least 2/);
    expect(attributeProblem("hand", "size", ["big", "big"], [], 2, 6)).toMatch(/twice/);
    expect(attributeProblem("hand", "size", ["a,b", "c"], [], 2, 6)).toMatch(/commas/);
    expect(attributeProblem("hand", "size", ["big", "small"], [], 2, 6)).toBeNull();
  });

  it("leaves the empty fields out", () => {
    expect(namesOf([" left ", "", "  ", "right"])).toEqual(["left", "right"]);
  });
});

describe("the Add Attribute dialog", () => {
  it("adds the Attribute and opens Sort Boxes over this page", async () => {
    answer((r) => (r.method === "POST" && r.path === "/api/attributes" ? { body: { boxes: 0 } } : undefined));
    answer((r) => (r.method === "POST" && r.path === "/api/sort-boxes" ? { status: 201, body: SORTING } : undefined));
    const onOpened = vi.fn();
    const onAdded = vi.fn();
    render(<AddAttributeDialog open pool={POOL} config={config} onClose={vi.fn()} onAdded={onAdded} onOpened={onOpened} onStarted={vi.fn()} />);
    const user = userEvent.setup();

    await user.selectOptions(screen.getByLabelText("Label"), "hand");
    await user.type(screen.getByLabelText("Attribute"), "maturity");
    await user.type(screen.getByLabelText("Choice 1"), "kid");
    await user.type(screen.getByLabelText("Choice 2"), "adult");
    await user.click(screen.getByRole("button", { name: "Add and start sorting" }));

    expect(bodyOf("POST", "/api/attributes")).toEqual({ action: "add", label: "hand", attribute: "maturity", choices: ["kid", "adult"] });
    expect(bodyOf("POST", "/api/sort-boxes")).toEqual({ label: "hand", attribute: "maturity" });
    expect(onAdded).toHaveBeenCalled();
    expect(onOpened).toHaveBeenCalledWith(SORTING);
  });

  it("starts sort-boxes --remote to sort on a phone or tablet", async () => {
    answer((r) => (r.path === "/api/attributes" ? { body: { boxes: 0 } } : undefined));
    answer((r) => (r.path === "/api/commands/sort-boxes" ? { status: 202, body: { id: "c7" } } : undefined));
    const onStarted = vi.fn();
    render(<AddAttributeDialog open pool={POOL} config={config} onClose={vi.fn()} onAdded={vi.fn()} onOpened={vi.fn()} onStarted={onStarted} />);
    const user = userEvent.setup();
    await user.type(screen.getByLabelText("Attribute"), "pose");
    await user.type(screen.getByLabelText("Choice 1"), "sitting");
    await user.type(screen.getByLabelText("Choice 2"), "lying");
    await user.click(screen.getByRole("switch"));
    await user.click(screen.getByRole("button", { name: "Add and start sorting" }));

    expect(bodyOf("POST", "/api/commands/sort-boxes")).toEqual({ label: "cat", attribute: "pose", remote: true });
    expect(onStarted).toHaveBeenCalledWith("c7");
  });

  it("only adds, for a Label without Boxes", async () => {
    answer((r) => (r.path === "/api/attributes" ? { body: { boxes: 0 } } : undefined));
    const onClose = vi.fn();
    render(<AddAttributeDialog open pool={POOL} config={config} onClose={onClose} onAdded={vi.fn()} onOpened={vi.fn()} onStarted={vi.fn()} />);
    const user = userEvent.setup();
    await user.selectOptions(screen.getByLabelText("Label"), "dog");
    await user.type(screen.getByLabelText("Attribute"), "size");
    await user.type(screen.getByLabelText("Choice 1"), "big");
    await user.type(screen.getByLabelText("Choice 2"), "small");

    expect(screen.getByRole("button", { name: "Add and start sorting" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Add" }));
    expect(requests("POST", "/api/sort-boxes")).toHaveLength(0);
    expect(onClose).toHaveBeenCalled();
  });
});

describe("the Edit Attribute dialog", () => {
  it("asks before removing a Choice, with the Boxes it unsets", async () => {
    answer((r) => (r.path === "/api/attributes" ? { body: { boxes: 5 } } : undefined));
    const onChanged = vi.fn();
    const three = { ...ORIENTATION, choices: [...ORIENTATION.choices, { choice: "unknown", boxes: 1 }] };
    render(<EditAttributeDialog label="hand" attribute={three} config={config} onClose={vi.fn()} onChanged={onChanged} />);
    const user = userEvent.setup();

    await user.click(screen.getAllByRole("button", { name: "Remove" })[0]!);
    expect(screen.getByText((_, el) => el?.tagName === "P" && /left from orientation: 5 hand Boxes lose it/.test(el.textContent ?? ""))).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Remove the Choice" }));

    expect(bodyOf("POST", "/api/attributes")).toEqual({ action: "remove-choice", label: "hand", attribute: "orientation", choices: [], choice: "left" });
    expect(onChanged).toHaveBeenCalled();
  });

  it("renames a Choice", async () => {
    answer((r) => (r.path === "/api/attributes" ? { body: { boxes: 4 } } : undefined));
    render(<EditAttributeDialog label="hand" attribute={ORIENTATION} config={config} onClose={vi.fn()} onChanged={vi.fn()} />);
    const user = userEvent.setup();

    await user.click(screen.getAllByRole("button", { name: "Rename" })[1]!);
    const field = screen.getByLabelText("Rename right to");
    await user.clear(field);
    await user.type(field, "rechts");
    await user.click(screen.getByRole("button", { name: "Save" }));

    expect(bodyOf("POST", "/api/attributes")).toEqual({ action: "rename-choice", label: "hand", attribute: "orientation", choices: [], choice: "right", to: "rechts" });
  });
});

describe("the Sort Boxes dialog", () => {
  it("lists each Label's Attribute with Boxes unset, and sorts the one picked over this page", async () => {
    answer((r) => (r.method === "POST" && r.path === "/api/sort-boxes" ? { status: 201, body: SORTING } : undefined));
    const onOpened = vi.fn();
    render(<SortBoxesDialog open pool={POOL} onClose={vi.fn()} onOpened={onOpened} onStarted={vi.fn()} />);

    expect(toSort(POOL)).toEqual([{ label: "hand", attribute: "orientation", unset: 3 }]);
    expect(screen.getByText("3 Boxes unset")).toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("button", { name: "Start sorting" }));

    expect(bodyOf("POST", "/api/sort-boxes")).toEqual({ label: "hand", attribute: "orientation" });
    expect(onOpened).toHaveBeenCalledWith(SORTING);
  });
});
