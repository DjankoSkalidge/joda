import { useState } from "react";
import { api, started, type RunDetail, type RunSummary, type RunTest } from "../api/client";
import { formatWhen } from "../numbers";
import { CommandStatus } from "./CommandStatus";

/** Why nothing can be tested now: a run trains or is tested, and both use the GPU (ADR 0023). */
export function gpuBusy(runs: RunSummary[] | undefined): string | null {
  const busy = runs?.find((r) => r.state === "running" || r.testing);
  if (!busy) return null;
  return busy.state === "running"
    ? `${busy.name} is training; testing waits until it has finished`
    : busy.quantizing
      ? `${busy.name} is being quantized, and uses the GPU; testing waits until it has finished`
      : `${busy.name} is being tested; one test at a time`;
}

/** Whether a run's newest test is on the current Test reserve, with a threshold; false when it cannot say. */
export function onCurrentReserve(detail: RunDetail): boolean {
  const newest = detail.tests.at(-1);
  return !!newest && newest.test_fingerprint === detail.current_fingerprint && newest.confidence !== null;
}

/** "Test reserve of Nov 22 · 18 images": which test set a test was measured on. */
export function testSetName(test: RunTest): string {
  const when = test.date ? `of ${formatWhen(test.date)}` : "";
  const images = test.images === null ? "" : ` · ${test.images.toLocaleString()} images`;
  return `${test.split === "val" ? "val Split" : "Test reserve"} ${when}${images}`.trim();
}

/** A button that starts `jdas test` on `runs`, then follows it until it ends. */
export function TestAgain(props: { runs: string[]; label: string; disabled: string | null; onEnd: () => void }) {
  const [commandId, setCommandId] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const start = async () => {
    setProblem(null);
    const result = await started(api.POST("/api/commands/test", { body: { runs: props.runs } }));
    if (!result.ok) return setProblem(result.detail);
    setCommandId(result.data.id);
    props.onEnd(); // the runs show "testing" at once
  };
  return (
    <div className="test-again">
      <button
        type="button"
        onClick={start}
        disabled={props.disabled !== null || props.runs.length === 0}
        title={props.disabled ?? "Score with the images reserved for Test now, so the scores compare with runs tested on them"}
      >
        {props.label}
      </button>
      {problem && <p className="hint is-problem" role="alert">{problem}</p>}
      <CommandStatus id={commandId} running="Testing on the current Test reserve…" done="Tested." onEnd={props.onEnd} />
    </div>
  );
}
