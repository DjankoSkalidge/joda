import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { sortingState } from "../test/fixtures";
import { answer, bodyOf, requests } from "../test/fakeApi";
import { LabelSplitOverlay } from "./LabelSplitOverlay";

describe("Sort Boxes over the Dashboard (ADR 0047)", () => {
  it("sorts with the Dashboard's API and closes with Close", async () => {
    const next = sortingState({ position: 2, image: "b.jpg", next_image: null, can_go_back: true });
    answer((r) => (r.method === "POST" && r.path === "/api/label-split/sort" ? { body: next } : undefined));
    answer((r) => (r.method === "DELETE" && r.path === "/api/label-split" ? { body: { sorted: 1, deleted: 0, skipped: 0 } } : undefined));
    const onClosed = vi.fn();
    render(<LabelSplitOverlay initial={sortingState()} onClosed={onClosed} />);
    const user = userEvent.setup();

    await user.click(screen.getByRole("button", { name: /right/ }));
    expect(bodyOf("POST", "/api/label-split/sort")).toEqual({ position: 1, option: 2 });
    expect(await screen.findByText("2 / 2")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Close" }));
    expect(onClosed).toHaveBeenCalledWith({ sorted: 1, deleted: 0, skipped: 0 });
  });

  it("closes it when the page is left, so the Pool is not held for nobody", async () => {
    render(<LabelSplitOverlay initial={sortingState()} onClosed={vi.fn()} />);

    window.dispatchEvent(new Event("pagehide"));

    await vi.waitFor(() => expect(requests("DELETE", "/api/label-split")).toHaveLength(1));
  });

  it("says so when it was closed meanwhile", async () => {
    answer((r) => (r.path === "/api/label-split/skip" ? { status: 404, body: { detail: "Sort Boxes is not open" } } : undefined));
    render(<LabelSplitOverlay initial={sortingState()} onClosed={vi.fn()} />);

    await userEvent.setup().click(screen.getByRole("button", { name: /Skip/ }));

    expect(await screen.findByText("Sort Boxes was closed")).toBeInTheDocument();
  });
});
