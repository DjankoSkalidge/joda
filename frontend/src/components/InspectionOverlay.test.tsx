import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeAll, describe, expect, test, vi } from "vitest";
import type { InspectionState, InspectionView as View } from "../api/client";
import { answer, bodyOf, requests } from "../test/fakeApi";
import { InspectionOverlay } from "./InspectionOverlay";

const BASE = "/api/inspections/1";
const LIMITS = { lowest: 0.05, highest: 0.95 };

const view: View = {
  predictions: [{ label: "cat", cx: 0.5, cy: 0.5, w: 0.2, h: 0.2, confidence: 0.8, from_tiles: false }],
  ground_truth_boxes: [{ label: "dog", cx: 0.3, cy: 0.3, w: 0.1, h: 0.1 }],
  ground_truth_status: "annotated", mistakes: null, in_test_reserve: true, error: null, notice: null,
};

function state(changes: Partial<InspectionState> = {}): InspectionState {
  return {
    id: "1", run: "001-yolo26m", folder: "/p/pool", labels: [{ name: "cat", color: "#e6194b" }, { name: "dog", color: "#3cb44b" }],
    messages: ["Model best.onnx on the CPU, Labels: cat, dog"], has_ground_truth: true, can_tile: true,
    position: 1, total: 3, image: "a.jpg", threshold: 0.25, tiled: false, only_mistakes: false, is_marked: false,
    marked: 0, busy: null, view, problem: null, ...changes,
  };
}

// jsdom loads no images: give them a photo's size, and fire load as a browser would.
beforeAll(() => {
  Object.defineProperty(HTMLImageElement.prototype, "naturalWidth", { configurable: true, get: () => 1600 });
  Object.defineProperty(HTMLImageElement.prototype, "naturalHeight", { configurable: true, get: () => 1000 });
});

function show(initial: InspectionState, onClosed = vi.fn()) {
  render(<InspectionOverlay initial={initial} limits={LIMITS} onClosed={onClosed} />);
  fireEvent.load(screen.getByRole("img"));
  return onClosed;
}

describe("an Inspection in the page", () => {
  test("draws no boxes until the image they belong on has loaded", () => {
    render(<InspectionOverlay initial={state()} limits={LIMITS} onClosed={vi.fn()} />);
    expect(screen.queryByText("cat 0.80")).not.toBeInTheDocument();

    fireEvent.load(screen.getByRole("img"));

    expect(screen.getByText("cat 0.80")).toBeInTheDocument();
  });

  test("shows the status line, the Predictions and the badge; Ground Truth only once B is pressed", async () => {
    const user = userEvent.setup();
    show(state());

    expect(screen.getByRole("status")).toHaveTextContent(/1 \/ 3\s+a\.jpg\s+threshold 0\.25\s+1 Prediction\s+\[annotated\]/);
    expect(screen.getByText("cat 0.80")).toBeInTheDocument();
    expect(screen.getByText("TEST RESERVE")).toBeInTheDocument();
    expect(screen.queryByText("dog")).not.toBeInTheDocument();

    await user.keyboard("b");

    expect(screen.getByText("dog")).toBeInTheDocument();
    expect(requests()).toEqual([]); // what is only looked at never reaches the server
  });

  test("Space hides the Predictions while it is held", () => {
    show(state());

    fireEvent.keyDown(window, { key: " " });
    expect(screen.queryByText("cat 0.80")).not.toBeInTheDocument();
    fireEvent.keyUp(window, { key: " " });
    expect(screen.getByText("cat 0.80")).toBeInTheDocument();
  });

  test("→ asks for the next image and shows it", async () => {
    const user = userEvent.setup();
    answer((r) => (r.method === "POST" && r.path === `${BASE}/next` ? { body: state({ position: 2, image: "b.jpg" }) } : undefined));
    show(state());

    await user.keyboard("{ArrowRight}");

    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/2 \/ 3\s+b\.jpg/));
  });

  test("while busy it waits for the server, then shows the image's boxes", async () => {
    answer((r) => (r.method === "GET" && r.path === BASE ? { body: state() } : undefined));
    show(state({ busy: { kind: "model", checking: null }, view: null }));

    expect(screen.getByRole("status")).toHaveTextContent("running the model…");
    expect(await screen.findByText("cat 0.80")).toBeInTheDocument();
    expect(requests("GET", BASE)[0]?.query).toEqual({ wait: "5" });
  });

  test("while busy, keys send nothing, and Esc stops a scan", async () => {
    const user = userEvent.setup();
    let stopped = false;
    answer((r) => (r.method === "POST" && r.path === `${BASE}/stop-scan` ? ((stopped = true), { body: state() }) : undefined));
    // The scan goes on until it is stopped.
    answer((r) => (r.method === "GET" && r.path === BASE
      ? { body: stopped ? state() : state({ busy: { kind: "scan", checking: 2 }, view: null }) }
      : undefined));
    show(state({ busy: { kind: "scan", checking: 1 }, view: null }));
    expect(screen.getByRole("status")).toHaveTextContent("checking 1 / 3 for Mistakes…");

    await user.keyboard("{ArrowRight}m");
    expect(requests("POST", `${BASE}/next`)).toEqual([]);
    expect(requests("PUT", `${BASE}/mark`)).toEqual([]);

    await user.keyboard("{Escape}");

    expect(await screen.findByText("cat 0.80")).toBeInTheDocument();
    expect(requests("POST", `${BASE}/stop-scan`)).toHaveLength(1);
    expect(requests("DELETE", BASE)).toEqual([]); // Esc stopped the scan; it did not close
  });

  test("M marks the image the page shows", async () => {
    const user = userEvent.setup();
    answer((r) => (r.method === "PUT" && r.path === `${BASE}/mark` ? { body: state({ is_marked: true, marked: 1 }) } : undefined));
    show(state({ position: 2, image: "b.jpg" }));

    await user.keyboard("m");

    expect(bodyOf("PUT", `${BASE}/mark`)).toEqual({ position: 2, marked: true });
    expect(await screen.findByRole("button", { name: "Unmark (M)" })).toBeInTheDocument();
  });

  test("+ sends the threshold one step up", async () => {
    const user = userEvent.setup();
    answer((r) => (r.method === "PUT" && r.path === `${BASE}/threshold` ? { body: state({ threshold: 0.3 }) } : undefined));
    show(state());

    await user.keyboard("+");

    await waitFor(() => expect(bodyOf("PUT", `${BASE}/threshold`)).toEqual({ value: 0.3 }));
    expect(screen.getByText("0.30")).toBeInTheDocument();
  });

  test("a refusal is shown and changes nothing", async () => {
    const user = userEvent.setup();
    answer((r) => (r.path === `${BASE}/tiles` ? { status: 409, body: { detail: "this Inspection cannot run the model on tiles" } } : undefined));
    show(state());

    await user.keyboard("t");

    expect(await screen.findByRole("alert")).toHaveTextContent("cannot run the model on tiles");
    expect(screen.getByRole("button", { name: "Tiles: off (T)" })).toBeInTheDocument();
  });

  test("Esc closes it and hands on the Marked images", async () => {
    const user = userEvent.setup();
    const result = { marked: ["a.jpg"], stopped_at: "a.jpg", position: 1, total: 3 };
    answer((r) => (r.method === "DELETE" && r.path === BASE ? { body: result } : undefined));
    const onClosed = show(state());

    await user.keyboard("{Escape}");

    await waitFor(() => expect(onClosed).toHaveBeenCalledWith(result));
  });

  test("an Inspection the server no longer has says so", async () => {
    const user = userEvent.setup();
    answer((r) => (r.path === `${BASE}/next` ? { status: 404, body: { detail: "no open Inspection '1'" } } : undefined));
    const onClosed = show(state());

    await user.keyboard("{ArrowRight}");
    await user.click(await screen.findByRole("button", { name: "Back to the Dashboard" }));

    expect(onClosed).toHaveBeenCalledWith(null);
  });
});
