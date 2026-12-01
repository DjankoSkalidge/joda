import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { annotatingState } from "../test/fixtures";
import { answer, bodyOf, requests } from "../test/fakeApi";
import { AnnotateOverlay } from "./AnnotateOverlay";

// The image stage follows its size; jsdom has no layout, so nothing to observe.
beforeAll(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
});
afterEach(() => window.localStorage.clear()); // the help shows again

const COUNTS = { annotated: 0, background: 0, skipped: 1, discarded: 0, suggested: 0, kept: 0 };

describe("Annotate over the Dashboard (ADR 0047)", () => {
  it("annotates with the Dashboard's API and closes with Close", async () => {
    const next = annotatingState({ position: 2, image: { name: "b.jpg", error: null }, can_go_back: true });
    answer((r) => (r.method === "POST" && r.path === "/api/annotate/skip" ? { body: next } : undefined));
    answer((r) => (r.method === "DELETE" && r.path === "/api/annotate" ? { body: COUNTS } : undefined));
    const onClosed = vi.fn();
    render(<AnnotateOverlay initial={annotatingState()} onClosed={onClosed} />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Start" })); // the help, the first time

    await user.click(screen.getByRole("button", { name: /Skip/ }));
    expect(bodyOf("POST", "/api/annotate/skip")).toEqual({ position: 1 });
    expect(await screen.findByText("2 / 2")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Close" }));
    expect(onClosed).toHaveBeenCalledWith(COUNTS);
  });

  it("closes it when the page is left, so the Pool is not held for nobody", async () => {
    render(<AnnotateOverlay initial={annotatingState()} onClosed={vi.fn()} />);

    window.dispatchEvent(new Event("pagehide"));

    await vi.waitFor(() => expect(requests("DELETE", "/api/annotate")).toHaveLength(1));
  });

  it("says so when it was closed meanwhile", async () => {
    answer((r) => (r.path === "/api/annotate/skip" ? { status: 404, body: { detail: "Annotate is not open" } } : undefined));
    render(<AnnotateOverlay initial={annotatingState()} onClosed={vi.fn()} />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Start" }));

    await user.click(screen.getByRole("button", { name: /Skip/ }));

    expect(await screen.findByText("Annotate was closed")).toBeInTheDocument();
  });
});
