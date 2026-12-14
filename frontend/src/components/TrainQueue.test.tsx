import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import type { QueuedRun, TrainQueue as Queue } from "../api/client";
import { answer, bodyOf, requests } from "../test/fakeApi";
import { TrainQueue } from "./TrainQueue";

function entry(id: string, name: string, refused: string | null = null): QueuedRun {
  return {
    id, name, queued: "2026-12-10T22:00:00", refused,
    request: {
      family: "yolo", model: null, name: null, note: id === "a" ? "first" : null, val: null, backgrounds: null,
      count: null, seed: null, only_labels: null, without_folders: null, by_attribute: {}, class_map: null, options: {},
    },
  };
}

function queue(paused: boolean, entries: QueuedRun[]): Queue {
  return { paused, running: paused ? null : "003-yolo26m", entries };
}

function show(state: Queue) {
  answer(() => ({ status: 204, body: null }));
  const onChanged = vi.fn();
  render(<TrainQueue queue={state} onChanged={onChanged} />);
  return { user: userEvent.setup(), onChanged };
}

describe("the Train queue", () => {
  test("shows nothing while no run is queued", () => {
    const { container } = render(<TrainQueue queue={queue(false, [])} onChanged={vi.fn()} />);
    expect(container).toBeEmptyDOMElement();
  });

  test("lists the queued runs with what they train, and the run they wait for", () => {
    show(queue(false, [entry("a", "004-yolo26m"), entry("b", "005-yolo26m")]));

    expect(screen.getByText("2 runs waiting, after 003-yolo26m")).toBeInTheDocument();
    expect(screen.getByText("yolo · first")).toBeInTheDocument();
  });

  test("moving a run later sends the new order", async () => {
    const { user, onChanged } = show(queue(false, [entry("a", "004-yolo26m"), entry("b", "005-yolo26m")]));

    await user.click(screen.getByRole("button", { name: "Move 004-yolo26m later" }));

    expect(bodyOf("PUT", "/api/queue/order")).toEqual({ ids: ["b", "a"] });
    expect(onChanged).toHaveBeenCalled();
  });

  test("a paused queue is resumed; a refused run says why and can be retried", async () => {
    const { user } = show(queue(true, [entry("a", "004-yolo26m", "there is a Training run '004-yolo26m' already"), entry("b", "005-yolo26m")]));

    expect(screen.getByText(/Refused: there is a Training run/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    await user.click(screen.getByRole("button", { name: "Resume" }));

    expect(requests("POST", "/api/queue/a/retry")).toHaveLength(1);
    expect(requests("POST", "/api/queue/resume")).toHaveLength(1);
  });

  test("a run is removed from the queue", async () => {
    const { user } = show(queue(false, [entry("a", "004-yolo26m")]));

    await user.click(screen.getByRole("button", { name: "Remove 004-yolo26m from the queue" }));

    expect(requests("DELETE", "/api/queue/a")).toHaveLength(1);
  });
});
