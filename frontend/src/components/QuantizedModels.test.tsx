import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import type { QuantizedModel, RunDetail, RunSummary, Scores } from "../api/client";
import { answer, bodyOf } from "../test/fakeApi";
import { progressPercent, QuantizedModels, quantizeReason, scoreChange, sizeChange } from "./QuantizedModels";

const START = "/api/commands/quantize";

function scores(map50_95: number): Scores {
  return { label: "all", images: 3, instances: 3, precision: 0.9, recall: 0.8, map50: 0.6, map50_95, f1: 0.85, own: null };
}

const fp16: QuantizedModel = {
  precision: "fp16", path: "/p/runs/021-yolo26x/models/fp16/model.onnx", made: "2026-12-02T10:15:00",
  size_bytes: 111_600_000, export_size_bytes: 222_900_000, split: "test", test_fingerprint: "abc",
  scores: scores(0.269), confidence: 0.35, baseline: scores(0.27), baseline_confidence: 0.34,
};

function summary(over: Partial<RunSummary> = {}): RunSummary {
  return { name: "021-yolo26x", state: "finished", onnx: true, testing: false, quantizing: false, quantized: [],
    quantizable: ["fp16", "int8"], progress: null, ...over } as RunSummary;
}

function detail(models: QuantizedModel[], newest = "abc", over: Partial<RunSummary> = {}): RunDetail {
  return { ...summary(over), quantized_models: models, tests: [{ test_fingerprint: newest }] } as unknown as RunDetail;
}

describe("the numbers", () => {
  test("say how much smaller it is and what quantizing cost, against the export", () => {
    expect(sizeChange(fp16)).toBe("−50%");
    expect(scoreChange(fp16)).toBe("−0.001");
    expect(scoreChange({ ...fp16, scores: scores(0.271) })).toBe("+0.001");
    expect(scoreChange({ ...fp16, baseline: null })).toBe("");
    expect(sizeChange({ ...fp16, export_size_bytes: null })).toBe("");
  });

  test("say why it cannot be made now", () => {
    expect(quantizeReason(summary(), [summary()])).toBeNull();
    expect(quantizeReason(summary({ onnx: false }), [])).toBe("This run has no ONNX export to quantize");
    const other = summary({ name: "022-yolo26m", testing: true, quantizing: true });
    expect(quantizeReason(summary(), [summary(), other])).toBe(
      "022-yolo26m is being quantized, and uses the GPU; wait until it has finished");
    expect(quantizeReason(summary(), [summary({ name: "023", state: "running" })])).toContain("023 is training");
  });
});

describe("the section", () => {
  test("offers to quantize a run that has none yet, and starts joda quantize", async () => {
    const user = userEvent.setup();
    answer((r) => (r.method === "POST" && r.path === START ? { status: 202, body: { id: "c1" } } : undefined));
    answer((r) => (r.path === "/api/commands/c1" ? { body: { id: "c1", exit_code: null, stdout: "", stderr: "" } } : undefined));
    const onEnd = vi.fn();
    render(<QuantizedModels summary={summary()} detail={detail([])} runs={[summary()]} onEnd={onEnd} />);

    expect(screen.queryByRole("table")).toBeNull();
    await user.click(screen.getByRole("button", { name: "Quantize to FP16" }));

    expect(bodyOf("POST", START)).toEqual({ run: "021-yolo26x", precision: "fp16" });
    expect(onEnd).toHaveBeenCalled();
    expect(await screen.findByText(/Quantizing/)).toBeInTheDocument();
  });

  test("shows each Quantized model's size, score and threshold, its path, and offers to make it again", () => {
    render(<QuantizedModels summary={summary({ quantized: ["fp16"] })} detail={detail([fp16])} onEnd={() => {}} />);

    const row = screen.getByRole("row", { name: /FP16/ });
    expect(row).toHaveTextContent("111.6 MB (−50%)");
    expect(row).toHaveTextContent("0.269 (−0.001)");
    expect(row).toHaveTextContent("0.35");
    expect(screen.getByLabelText("FP16")).toHaveValue(fp16.path);
    expect(screen.getByRole("button", { name: "Make FP16 again" })).toBeEnabled();
    expect(screen.queryByText(/another Test reserve/)).toBeNull();
  });

  test("says when the run was tested since on another Test reserve", () => {
    render(<QuantizedModels summary={summary()} detail={detail([fp16], "newer")} onEnd={() => {}} />);

    expect(screen.getByText(/tested since on another Test reserve/)).toBeInTheDocument();
  });

  test("is not there while the run trains, and cannot quantize a run without an export", () => {
    const { rerender } = render(
      <QuantizedModels summary={summary({ state: "running" })} detail={detail([])} onEnd={() => {}} />);
    expect(screen.queryByRole("button")).toBeNull();

    rerender(<QuantizedModels summary={summary({ onnx: false })} detail={detail([])} onEnd={() => {}} />);
    expect(screen.getByRole("button", { name: "Quantize to FP16" })).toBeDisabled();
  });

  test("offers INT8 only for a run that can be quantized to it (ADR 0054)", async () => {
    const user = userEvent.setup();
    answer((r) => (r.method === "POST" && r.path === START ? { status: 202, body: { id: "c2" } } : undefined));
    answer((r) => (r.path === "/api/commands/c2" ? { body: { id: "c2", exit_code: null, stdout: "", stderr: "" } } : undefined));
    const { rerender } = render(<QuantizedModels summary={summary()} detail={detail([])} runs={[summary()]} onEnd={() => {}} />);

    await user.click(screen.getByRole("button", { name: "Quantize to INT8" }));
    expect(bodyOf("POST", START)).toEqual({ run: "021-yolo26x", precision: "int8" });

    const detr = summary({ quantizable: ["fp16"] });
    rerender(<QuantizedModels summary={detr} detail={detail([])} runs={[detr]} onEnd={() => {}} />);
    expect(screen.getByRole("button", { name: "Quantize to FP16" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Quantize to INT8" })).toBeNull();
  });

  test("shows how far quantizing has got", () => {
    const progress = { step: "calibrating", done: 40, total: 160 };
    render(<QuantizedModels summary={summary({ testing: true, quantizing: true })}
      detail={detail([], "abc", { progress })} onEnd={() => {}} />);

    const meter = screen.getByRole("meter", { name: "calibrating: 40 of 160 images" });
    expect(meter).toHaveAttribute("aria-valuenow", "40");
    expect(progressPercent(progress)).toBe("25%");
    expect(progressPercent(null)).toBe("");
  });
});
