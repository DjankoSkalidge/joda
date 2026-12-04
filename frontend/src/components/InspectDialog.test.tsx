import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import type { InspectionState, RunDetail, RunSummary } from "../api/client";
import { config, test as runTest } from "../test/fixtures";
import { answer, bodyOf, requests } from "../test/fakeApi";
import { WindowsContext } from "../windows";
import { InspectDialog } from "./InspectDialog";

const HERE = "/api/inspections";
const WINDOW = "/api/commands/inspect";
const OPENED = { id: "1" } as InspectionState;

const RUNS = [
  { name: "001-yolo26m", onnx: true, note: null, scores: null, quantized: [] },
  { name: "002-yolo26m", onnx: false, note: null, scores: null, quantized: [] },
  { name: "003-yolo26m", onnx: true, note: null, scores: null, quantized: ["fp16"] },
] as unknown as RunSummary[];

function detail(changes: Partial<RunDetail> = {}): RunDetail {
  return { from_pool: true, current_fingerprint: "now", tests: [{ ...runTest("now", "2026-12-01"), by: "train" }], ...changes } as RunDetail;
}

function dialog(props: { detail?: RunDetail; inWindow?: boolean } = {}) {
  answer((r) => (r.method === "GET" && r.path.startsWith("/api/runs/") ? { body: props.detail ?? detail() } : undefined));
  answer((r) => (r.method === "POST" && r.path === HERE ? { status: 201, body: OPENED } : undefined));
  answer((r) => (r.method === "POST" && r.path === WINDOW ? { status: 202, body: { id: "c1" } } : undefined));
  const onOpened = vi.fn();
  const onClose = vi.fn();
  const onWindow = vi.fn();
  render(
    <WindowsContext.Provider value={{ inWindow: props.inWindow ?? false, onWindow }}>
      <InspectDialog open runs={RUNS} config={config} onClose={onClose} onOpened={onOpened} />
    </WindowsContext.Provider>,
  );
  return { user: userEvent.setup(), onOpened, onClose, onWindow };
}

const inspect = (user: ReturnType<typeof userEvent.setup>) => user.click(screen.getByRole("button", { name: "Inspect" }));
const loaded = () => waitFor(() => expect(requests("GET").length).toBeGreaterThan(0));

describe("the Inspect dialog", () => {
  test("offers only the runs with an ONNX model, newest first", () => {
    dialog();
    const options = screen.getAllByRole("option", { name: /yolo26m/ }).map((o) => o.textContent);
    expect(options).toEqual(["003-yolo26m", "001-yolo26m"]);
  });

  test("opens the newest model on the Test reserve as it is now", async () => {
    const { user, onOpened, onClose } = dialog();
    await loaded();
    await inspect(user);
    await waitFor(() => expect(onOpened).toHaveBeenCalledWith(OPENED));
    expect(onClose).toHaveBeenCalled();
    expect(bodyOf("POST", HERE)).toEqual({
      run: "003-yolo26m", on: "test_reserve", folder: null, status: [], mistakes: false,
      min_confidence: null, start_from: null, precision: null,
    });
  });

  test("a run not trained from the Pool is inspected on its own test Split", async () => {
    const { user, onOpened } = dialog({ detail: detail({ from_pool: false }) });
    await screen.findByText("Not trained from this Pool: its own test Split");
    await inspect(user);
    await waitFor(() => expect(onOpened).toHaveBeenCalled());
    expect(bodyOf("POST", HERE)).toMatchObject({ on: "test" });
  });

  test("the Pool, Only Mistakes, a start image, a threshold and the FP16 model", async () => {
    const { user, onOpened } = dialog();
    await loaded();
    await user.click(screen.getByText("Pool"));
    await user.click(screen.getByRole("checkbox", { name: /Only Mistakes/ }));
    await user.type(screen.getByLabelText("Start from"), " b.jpg ");
    await user.type(screen.getByLabelText("Confidence threshold to start with"), "0.4");
    await user.selectOptions(screen.getByLabelText("Inspect with"), "fp16");
    await inspect(user);
    await waitFor(() => expect(onOpened).toHaveBeenCalled());
    expect(bodyOf("POST", HERE)).toEqual({
      run: "003-yolo26m", on: "pool", folder: null, status: [], mistakes: true,
      min_confidence: 0.4, start_from: "b.jpg", precision: "fp16",
    });
  });

  test("a folder, in its window when windows are preferred", async () => {
    const { user, onWindow } = dialog({ inWindow: true });
    await loaded();
    await user.click(screen.getByText("Folder"));
    await user.type(screen.getByLabelText("Folder of images"), "/data/new");
    await inspect(user);
    await waitFor(() => expect(onWindow).toHaveBeenCalledWith("c1"));
    expect(bodyOf("POST", WINDOW)).toMatchObject({ on: "folder", folder: "/data/new" });
  });
});
