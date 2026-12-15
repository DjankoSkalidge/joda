import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import type { RunSummary } from "../api/client";
import { answer, bodyOf } from "../test/fakeApi";
import { ExportDialog, exportReason } from "./ExportDialog";

const START = "/api/commands/quantize";

function run(name: string, over: Partial<RunSummary> = {}): RunSummary {
  return { name, state: "finished", onnx: true, testing: false, quantizing: false, quantized: [], scores: null, note: null,
    quantizable: ["fp16", "int8"], progress: null, ...over } as RunSummary;
}

const runs = [run("001-yolo26m"), run("002-yolo26x", { quantized: ["fp16"] }), run("003-yolo26n", { onnx: false })];

describe("the Export dialog", () => {
  test("offers the runs with an ONNX export, newest first, and starts joda quantize on the one chosen", async () => {
    const user = userEvent.setup();
    answer((r) => (r.method === "POST" && r.path === START ? { status: 202, body: { id: "c7" } } : undefined));
    const onStarted = vi.fn();
    render(<ExportDialog open runs={runs} onClose={vi.fn()} onStarted={onStarted} />);

    const choice = screen.getByLabelText("Training run");
    expect([...choice.querySelectorAll("option")].map((o) => o.value)).toEqual(["002-yolo26x", "001-yolo26m"]);
    await user.selectOptions(choice, "001-yolo26m");
    expect(screen.getByRole("radio", { name: /FP16/ })).toBeChecked();
    await user.click(screen.getByRole("button", { name: "Quantize to FP16" }));

    expect(bodyOf("POST", START)).toEqual({ run: "001-yolo26m", precision: "fp16" });
    expect(onStarted).toHaveBeenCalledWith("001-yolo26m", "c7");
  });

  test("says when the run has a model of that precision already, which it replaces", () => {
    render(<ExportDialog open runs={runs} onClose={vi.fn()} onStarted={vi.fn()} />);

    expect(screen.getByText(/002-yolo26x already has its FP16 model/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Make FP16 again" })).toBeEnabled();
  });

  test("a refused request shows why", async () => {
    const user = userEvent.setup();
    answer((r) => (r.path === START ? { status: 409, body: { detail: "002-yolo26x is training" } } : undefined));
    const onStarted = vi.fn();
    render(<ExportDialog open runs={runs} onClose={vi.fn()} onStarted={onStarted} />);
    await user.click(screen.getByRole("button", { name: "Make FP16 again" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("002-yolo26x is training");
    expect(onStarted).not.toHaveBeenCalled();
  });

  test("offers INT8 for a YOLO run, and falls back to FP16 for a run that cannot have it (ADR 0054)", async () => {
    const user = userEvent.setup();
    answer((r) => (r.method === "POST" && r.path === START ? { status: 202, body: { id: "c8" } } : undefined));
    const detr = run("004-rf-detr-medium", { quantizable: ["fp16"] });
    render(<ExportDialog open runs={[detr, ...runs]} onClose={vi.fn()} onStarted={vi.fn()} />);

    await user.selectOptions(screen.getByLabelText("Training run"), "001-yolo26m");
    await user.click(screen.getByRole("radio", { name: /INT8/ }));
    expect(screen.getByRole("button", { name: "Quantize to INT8" })).toBeEnabled();

    await user.selectOptions(screen.getByLabelText("Training run"), "004-rf-detr-medium");
    expect(screen.getByRole("radio", { name: /INT8/ })).toBeDisabled();
    expect(screen.getByRole("radio", { name: /FP16/ })).toBeChecked();
    await user.click(screen.getByRole("button", { name: "Quantize to FP16" }));
    expect(bodyOf("POST", START)).toEqual({ run: "004-rf-detr-medium", precision: "fp16" });
  });

  test("with no exported run, there is nothing to choose", () => {
    render(<ExportDialog open runs={[run("003-yolo26n", { onnx: false })]} onClose={vi.fn()} onStarted={vi.fn()} />);

    expect(screen.getByText(/No Training run has an ONNX export yet/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Quantize to FP16" })).toBeDisabled();
  });
});

describe("why Export cannot start", () => {
  test("no run has an export, or the GPU is in use", () => {
    expect(exportReason([])).toBe("No Training run has an ONNX export yet");
    expect(exportReason(runs)).toBeNull();
    expect(exportReason([...runs, run("004-yolo26m", { state: "running" })])).toBe(
      "004-yolo26m is training, and uses the GPU; wait until it has finished");
  });
});
