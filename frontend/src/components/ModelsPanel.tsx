import { useCallback, useEffect, useState } from "react";
import { api, problemOf, started, type Config, type InspectionState, type Precision, type RunDetail, type RunSummary, type Scores } from "../api/client";
import { formatDuration, formatScore, formatWhen } from "../numbers";
import { usePoll } from "../usePoll";
import { openHere, useWindows } from "../windows";
import { MistakesCheck } from "./AnnotationsPanel";
import { CompareRuns } from "./CompareRuns";
import { EpochChart } from "./EpochChart";
import { FolderField } from "./FolderField";
import { QuantizedModels } from "./QuantizedModels";
import { gpuBusy, onCurrentReserve, TestAgain, testSetName } from "./TestRuns";

const STATE_WORDS: Record<RunSummary["state"], string> = {
  running: "running",
  finished: "finished",
  stopped: "stopped",
  failed: "failed",
  crashed: "crashed",
};

/** A bar per Training run, newest first; opening one (or several) shows its scores, its epochs and what to do with it. */
export function ModelsPanel(props: {
  runs?: RunSummary[];
  config?: Config;
  poolLabels?: string[];
  onTrain: () => void;
  onStarted: () => void;
  onInspect: (inspection: InspectionState) => void;
  /** A run to open and scroll to, such as the one Export just started on; `at` tells two asks for one run apart. */
  focus?: { run: string; at: number } | null;
}) {
  const runs = [...(props.runs ?? [])].reverse();
  const busy = gpuBusy(props.runs);
  // Several runs can be open at once, to compare them; until one is opened or closed, the newest is.
  const [opened, setOpened] = useState<ReadonlySet<string> | null>(null);
  const newest = runs[0]?.name;
  const shown = opened ?? new Set(newest ? [newest] : []);
  const toggle = (name: string) => {
    const next = new Set(shown);
    if (!next.delete(name)) next.add(name);
    setOpened(next);
  };
  const { focus } = props;
  useEffect(() => {
    if (!focus) return;
    setOpened((now) => new Set([...(now ?? (newest ? [newest] : [])), focus.run]));
    // once the overlay has slid in and the run's body is there
    const timer = window.setTimeout(() => document.getElementById(runId(focus.run))?.scrollIntoView?.({ block: "start", behavior: "smooth" }), 350);
    return () => window.clearTimeout(timer);
    // only when asked again, not whenever the newest run changes
  }, [focus]);

  return (
    <>
      <div className="models-head">
        <p className="muted">{runs.length === 0 ? "No Training runs yet." : `${runs.length} Training run${runs.length === 1 ? "" : "s"}`}</p>
        <button type="button" className="primary" onClick={props.onTrain}>
          + New Training run
        </button>
      </div>
      <ul className="runs">
        {runs.map((run) => {
          const isOpen = shown.has(run.name);
          return (
            <li key={run.name} id={runId(run.name)} className={`run ${isOpen ? "is-open" : ""}`}>
              <button type="button" className="run-bar" onClick={() => toggle(run.name)} aria-expanded={isOpen}>
                <span className="chevron" aria-hidden="true">{isOpen ? "▾" : "▸"}</span>
                <span className="run-name">{run.name}</span>
                <span className={`state-tag state-${run.testing ? "running" : run.state}`}>
                  {(run.state === "running" || run.testing) && <span className="pulse" aria-hidden="true" />}
                  {run.quantizing ? "quantizing" : run.testing ? "testing" : STATE_WORDS[run.state]}
                </span>
                <span className="run-note muted">
                  {props.poolLabels && run.labels && run.labels.length < props.poolLabels.length && (
                    <span className="subset-tag" title="trained on these Labels only">{run.labels.join(", ")}</span>
                  )}
                  {run.without_folders && (
                    <span className="subset-tag" title={`left out: ${run.without_folders.join(", ")}`}>
                      without {run.without_folders.length} {run.without_folders.length === 1 ? "folder" : "folders"}
                    </span>
                  )}
                  {run.quantized.map((precision) => (
                    <span key={precision} className="subset-tag" title={`has a ${precision.toUpperCase()} Quantized model`}>
                      {precision.toUpperCase()}
                    </span>
                  ))}
                  {run.note}
                </span>
                <span className="run-score" title="mAP50-95 on the test Split">
                  {run.scores ? formatScore(run.scores.map50_95) : ""}
                </span>
              </button>
              {isOpen && props.config && (
                <RunBody summary={run} runs={props.runs} config={props.config} poolLabels={props.poolLabels} busy={busy} onStarted={props.onStarted} onInspect={props.onInspect} />
              )}
            </li>
          );
        })}
      </ul>
      {runs.length > 0 && <CompareRuns runs={runs} poolLabels={props.poolLabels} />}
    </>
  );
}

/** The element id of a run's bar and body, to scroll to. */
function runId(name: string): string {
  return `run-${name}`;
}

function RunBody(props: {
  summary: RunSummary; runs?: RunSummary[]; config: Config; poolLabels?: string[]; busy: string | null; onStarted: () => void;
  onInspect: (inspection: InspectionState) => void;
}) {
  const { summary, config } = props;
  const name = summary.name;
  const load = useCallback(async () => {
    const { data, error, response } = await api.GET("/api/runs/{name}", { params: { path: { name } } });
    return data ? { data } : { problem: problemOf(response, error) };
  }, [name]);
  const polled = usePoll<RunDetail>(load, summary.state === "running" || summary.testing ? 5 : 60);
  const detail = polled.data;
  const { refresh } = polled;
  const { onStarted } = props;
  const tested = useCallback(() => {
    refresh();
    onStarted();
  }, [refresh, onStarted]);
  const planned = typeof detail?.settings?.epochs === "number" ? detail.settings.epochs : null;
  const done = detail?.epochs.length ?? 0;

  return (
    <div className="run-body">
      <dl className="stat-list">
        <div>
          <dt>Model</dt>
          <dd>{summary.model ?? "–"} {summary.family && <span className="muted">({summary.family})</span>}</dd>
        </div>
        <div>
          <dt>Started</dt>
          <dd>
            {formatWhen(summary.date)}
            {summary.date && (summary.ended || summary.state === "running") && (
              <span className="muted"> · {formatDuration(summary.date, summary.ended)}{summary.ended ? "" : " so far"}</span>
            )}
          </dd>
        </div>
        {summary.labels && (
          <div>
            <dt>Labels</dt>
            <dd>
              {summary.labels.join(", ")}
              {props.poolLabels && summary.labels.length < props.poolLabels.length && (
                <span className="muted"> (of {props.poolLabels.length})</span>
              )}
            </dd>
          </div>
        )}
        {summary.without_folders && (
          <div>
            <dt>Left out</dt>
            <dd>{summary.without_folders.map((f) => (f === "by-hand" ? "Added by hand" : f)).join(", ")}</dd>
          </div>
        )}
        {(summary.reserve_draw > 1 || detail?.earlier_draw) && (
          <div>
            <dt>Reserve draw</dt>
            <dd>
              {summary.reserve_draw}
              {detail?.earlier_draw && <span className="muted"> (an earlier one: the Test reserve was reshuffled since)</span>}
            </dd>
          </div>
        )}
        {summary.stopped_during && (
          <div>
            <dt>Stopped</dt>
            <dd>while {summary.stopped_during === "test" ? "testing" : "exporting"}</dd>
          </div>
        )}
      </dl>
      {summary.error && <p className="notice is-problem">{summary.error}</p>}

      {summary.state === "running" && planned && (
        <div className="progress">
          <span className="meter" role="meter" aria-valuemin={0} aria-valuemax={planned} aria-valuenow={done} aria-label={`epoch ${done} of ${planned}`}>
            <span className="meter-fill" style={{ width: `${Math.min(1, done / planned) * 100}%` }} />
          </span>
          <span className="meter-value">epoch {done} of {planned}</span>
        </div>
      )}

      {detail && <EpochChart epochs={detail.epochs} planned={planned} />}
      {detail && summary.scores && <ScoreTable overall={summary.scores} labels={detail.label_scores} split={summary.split} confidence={summary.confidence} />}
      {detail && <RunTests detail={detail} busy={props.busy} onEnd={tested} />}
      {detail && <QuantizedModels summary={summary} detail={detail} runs={props.runs} onEnd={tested} />}

      <RunActions summary={summary} detail={detail} config={config} onStarted={props.onStarted} onInspect={props.onInspect} />
      <DeleteRun summary={summary} trainedFromIt={detail?.trained_from_it ?? []} onDeleted={props.onStarted} />
    </div>
  );
}

/** Every test of the run, and a way to test it on the current Test reserve when its newest test is not (ADR 0023). */
function RunTests(props: { detail: RunDetail; busy: string | null; onEnd: () => void }) {
  const { detail } = props;
  const current = onCurrentReserve(detail);
  const newest = detail.tests.at(-1);
  if (!newest || detail.state === "running") return null;
  return (
    <div className="run-tests">
      {detail.tests.length > 1 && (
        <table className="numbers">
          <caption>Tests, oldest first; the scores above are the newest</caption>
          <thead>
            <tr>
              <th>Tested on</th>
              <th className="number">mAP50-95</th>
              <th className="number">F1</th>
              <th className="number" title="The Confidence threshold where F1 was best">Threshold</th>
            </tr>
          </thead>
          <tbody>
            {detail.tests.map((test, i) => (
              <tr key={i}>
                <td>
                  {testSetName(test)}
                  {test.by === "train" && <span className="muted"> · when trained</span>}
                  {test.test_fingerprint === detail.current_fingerprint && <span className="muted"> · current</span>}
                </td>
                <td className="number">{formatScore(test.scores.map50_95)}</td>
                <td className="number">{formatScore(test.scores.f1)}</td>
                <td className="number">{test.confidence === null ? "–" : test.confidence.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {detail.earlier_draw && (
        <p className="hint">
          Trained under Reserve draw {detail.reserve_draw}, before the Test reserve was reshuffled: it learned from some
          of the images reserved now, so jdas does not test it on them. Its scores are from its own draw.
        </p>
      )}
      {!current && detail.current_fingerprint && !detail.earlier_draw && (
        <>
          <p className="hint">
            {newest.test_fingerprint === detail.current_fingerprint
              ? "Tested before the Confidence threshold was recorded: testing it again adds the threshold and F1."
              : "Tested on an older Test reserve: test it again to compare it with runs tested on the current one."}
          </p>
          <TestAgain runs={[detail.name]} label="Test on the current Test reserve" disabled={props.busy} onEnd={props.onEnd} />
        </>
      )}
    </div>
  );
}

export function ScoreTable(props: { overall: Scores; labels: Scores[]; split: string | null; confidence: number | null }) {
  const rows = [props.overall, ...props.labels];
  const hasF1 = rows.some((row) => row.f1 !== null && row.f1 !== undefined);
  const hasOwn = props.labels.some((row) => row.own);
  return (
    <table className="numbers">
      <caption>
        Scores on the {props.split ?? "test"} Split
        {props.confidence !== null && (
          <span title="The Confidence threshold where F1 was best. mAP does not depend on a threshold; precision, recall and F1 do. Inspect starts here.">
            {" "}· precision, recall and F1 at Confidence threshold {props.confidence.toFixed(2)}
          </span>
        )}
      </caption>
      <thead>
        <tr>
          <th>Label</th>
          <th className="number">Precision</th>
          <th className="number">Recall</th>
          {hasF1 && <th className="number">F1</th>}
          <th className="number">mAP50</th>
          <th className="number">mAP50-95</th>
          {hasOwn && (
            <th className="number" title="Each Label's own Confidence threshold: where its F1 was best on the val Split, with its F1 on this Split there (ADR 0033)">
              Own threshold
            </th>
          )}
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.label} className={row.label === "all" ? "is-total" : ""}>
            <td>{row.label}</td>
            <td className="number">{formatScore(row.precision)}</td>
            <td className="number">{formatScore(row.recall)}</td>
            {hasF1 && <td className="number">{formatScore(row.f1)}</td>}
            <td className="number">{formatScore(row.map50)}</td>
            <td className="number">{formatScore(row.map50_95)}</td>
            {hasOwn && <OwnCell row={row} />}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function OwnCell(props: { row: Scores }) {
  const { own, label } = props.row;
  if (label === "all") return <td className="number" />;
  if (!own) return <td className="number" title="No threshold of its own: no val Boxes of this Label, or no val Split to choose one on">–</td>;
  return (
    <td className="number" title={`At ${own.confidence.toFixed(2)}: precision ${formatScore(own.precision)}, recall ${formatScore(own.recall)}`}>
      {own.confidence.toFixed(2)} · F1 {formatScore(own.f1)}
    </td>
  );
}

function RunActions(props: {
  summary: RunSummary; detail?: RunDetail; config: Config; onStarted: () => void;
  onInspect: (inspection: InspectionState) => void;
}) {
  const { summary, detail, config } = props;
  const windowsReason = config.windows.reason ?? null;
  const noModel = summary.onnx ? null : "This run has no ONNX model to inspect with";
  const windows = useWindows();
  const [folder, setFolder] = useState("");
  const [choosing, setChoosing] = useState(false);
  const [mistakes, setMistakes] = useState(false);
  const [precision, setPrecision] = useState<Precision | "">(""); // "": the ONNX export itself
  const [problem, setProblem] = useState<string | null>(null);
  const [opening, setOpening] = useState(false);
  const [stopping, setStopping] = useState<string | null>(null);

  const inspect = async (on: "test" | "test_reserve" | "folder") => {
    setProblem(null);
    setOpening(true);
    const quantized = detail?.quantized_models.some((m) => m.precision === precision) ? precision || null : null;
    const body = { run: summary.name, on, folder: on === "folder" ? folder.trim() : null, status: [], mistakes, precision: quantized };
    const result = await openHere(windows.inWindow, () => api.POST("/api/inspections", { body }),
      () => api.POST("/api/commands/inspect", { body }));
    setOpening(false);
    if (!result.ok) return setProblem(result.detail);
    if ("window" in result.data) return windows.onWindow(result.data.window);
    props.onInspect(result.data.view);
  };

  const stop = async (mode: "test" | "skip-test") => {
    setProblem(null);
    const result = await started(
      api.POST("/api/runs/{name}/stop", { params: { path: { name: summary.name } }, body: { mode } }),
    );
    if (!result.ok) return setProblem(result.detail);
    setStopping(mode === "test" ? "Stopping; the best model so far is tested next…" : "Stopping without testing…");
    props.onStarted();
  };

  const inspectReason = noModel ?? (opening ? "Loading the model…" : null);
  // Two buttons only when they would show different images or Boxes (ADR 0027).
  const trainedOn = detail?.tests.find((t) => t.by === "train")?.test_fingerprint ?? null;
  const reserveChanged = !!detail?.from_pool && !!detail.current_fingerprint && trainedOn !== detail.current_fingerprint;
  return (
    <div className="run-actions">
      {summary.state === "running" ? (
        <div className="button-row">
          <button type="button" onClick={() => stop("test")} title="Like Ctrl+C: stop training, then test and export the best model so far">
            Stop and test
          </button>
          <button type="button" className="danger" onClick={() => stop("skip-test")} title="Stop training; keep the weights, skip testing and exporting">
            Stop without testing
          </button>
        </div>
      ) : (
        <>
          {reserveChanged && (
            <p className="hint">The Test reserve has changed since this run was trained: its images or Boxes differ from the run's test Split.</p>
          )}
          <div className="button-row">
            {reserveChanged ? (
              <>
                <button type="button" className="primary" onClick={() => inspect("test_reserve")} disabled={inspectReason !== null} title={inspectReason ?? "The Pool's Test reserve with its Boxes as they are now, as jdas test scores it"}>
                  Inspect the Test reserve (now)
                </button>
                <button type="button" onClick={() => inspect("test")} disabled={inspectReason !== null} title={inspectReason ?? "The copy the run was trained and first tested with, Boxes as they were then"}>
                  Inspect its test Split (as trained)
                </button>
              </>
            ) : (
              <button type="button" className="primary" onClick={() => inspect("test")} disabled={inspectReason !== null} title={inspectReason ?? "The images every run is scored on"}>
                Inspect on the Test reserve
              </button>
            )}
            <button type="button" onClick={() => setChoosing(!choosing)} disabled={inspectReason !== null} title={inspectReason ?? undefined} aria-expanded={choosing}>
              Inspect a folder…
            </button>
          </div>
          <MistakesCheck checked={mistakes} onChange={setMistakes} />
          {!!detail?.quantized_models.length && (
            <label className="model-choice">
              Inspect with{" "}
              <select value={precision} onChange={(event) => setPrecision(event.target.value as Precision | "")}>
                <option value="">the ONNX export (FP32)</option>
                {detail.quantized_models.map((m) => (
                  <option key={m.precision} value={m.precision}>its {m.precision.toUpperCase()} model</option>
                ))}
              </select>
            </label>
          )}
          {choosing && (
            <form
              className="form"
              onSubmit={(event) => {
                event.preventDefault();
                void inspect("folder");
              }}
            >
              <FolderField
                id={`inspect-folder-${summary.name}`}
                label="Folder of images"
                value={folder}
                onChange={setFolder}
                dialogTitle="Choose a folder of images to inspect"
                windowsReason={windowsReason}
                required
              />
              <button type="submit" className="primary">Inspect this folder</button>
            </form>
          )}
        </>
      )}
      {stopping && summary.state === "running" && <p className="status is-running"><span className="pulse" aria-hidden="true" /> {stopping}</p>}
      {problem && <p className="hint is-problem" role="alert">{problem}</p>}
      {opening && <p className="status is-running"><span className="pulse" aria-hidden="true" /> Loading the model…</p>}
    </div>
  );
}

/** Delete run, then an inline confirmation: the folder is deleted for good (ADR 0020). */
function DeleteRun(props: { summary: RunSummary; trainedFromIt: string[]; onDeleted: () => void }) {
  const { summary, trainedFromIt } = props;
  const [confirming, setConfirming] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const running = summary.state === "running" ? "Stop it first: a run cannot be deleted while it trains" : null;

  const remove = async () => {
    setProblem(null);
    setDeleting(true);
    const result = await started(api.DELETE("/api/runs/{name}", { params: { path: { name: summary.name } } }));
    setDeleting(false);
    if (!result.ok) return setProblem(result.detail);
    setConfirming(false);
    props.onDeleted();
  };

  return (
    <div className="run-delete">
      {!confirming || running ? (
        <button type="button" className="danger" onClick={() => setConfirming(true)} disabled={running !== null} title={running ?? undefined}>
          Delete run
        </button>
      ) : (
        <div className="confirm" role="alertdialog" aria-label={`Delete ${summary.name}?`}>
          <p>
            <strong>Delete {summary.name}?</strong> Its weights, Training set and scores are deleted and cannot be restored.
          </p>
          {trainedFromIt.length > 0 && (
            <p className="hint is-problem">
              {trainedFromIt.join(", ")} {trainedFromIt.length === 1 ? "was" : "were"} trained from its weights; their
              records keep the path and hash, but the file will be gone.
            </p>
          )}
          <div className="button-row">
            <button type="button" className="danger" onClick={remove} disabled={deleting}>
              {deleting ? "Deleting…" : "Delete for good"}
            </button>
            <button type="button" onClick={() => setConfirming(false)} disabled={deleting}>
              Cancel
            </button>
          </div>
        </div>
      )}
      {problem && <p className="hint is-problem" role="alert">{problem}</p>}
    </div>
  );
}
