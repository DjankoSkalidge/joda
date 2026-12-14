import { useState } from "react";
import { api, started, type RunDetail, type RunSummary, type RunTest } from "../api/client";
import { busyRun, formatWhen } from "../numbers";
import { useSubmit } from "../useSubmit";
import { CommandStatus } from "./CommandStatus";
import { ProblemLine } from "./Modal";

/** Why nothing can be tested now: a run trains or is tested, and both use the GPU (ADR 0023). */
export function gpuBusy(runs: RunSummary[] | undefined): string | null {
  const busy = busyRun(runs);
  if (!busy) return null;
  const { run, doing } = busy;
  if (doing === "training") return `${run.name} is training; testing waits until it has finished`;
  if (doing === "quantizing") return `${run.name} is being quantized, and uses the GPU; testing waits until it has finished`;
  return `${run.name} is being tested; one test at a time`;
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

/** A button that starts `joda test` on `runs`, then follows it until it ends. */
export function TestAgain(props: { runs: string[]; label: string; disabled: string | null; onEnd: () => void }) {
  const [commandId, setCommandId] = useState<string | null>(null);
  const { problem, send } = useSubmit();
  const start = async () => {
    const result = await send(() => started(api.POST("/api/commands/test", { body: { runs: props.runs } })));
    if (!result) return;
    setCommandId(result.data.id);
    props.onEnd(); // the runs show "testing" at once
  };
  return (
    <div className="test-again">
      <button
        type="button"
        onClick={() => void start()}
        disabled={props.disabled !== null || props.runs.length === 0}
        title={props.disabled ?? "Score with the images reserved for Test now, so the scores compare with runs tested on them"}
      >
        {props.label}
      </button>
      <ProblemLine problem={problem} />
      <CommandStatus id={commandId} running="Testing on the current Test reserve…" done="Tested." onEnd={props.onEnd} />
    </div>
  );
}
