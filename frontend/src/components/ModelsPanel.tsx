import { useCallback, useState } from "react";
import { api, problemOf, started, type Config, type RunDetail, type RunSummary, type Scores } from "../api/client";
import { formatDuration, formatScore, formatWhen } from "../numbers";
import { usePoll } from "../usePoll";
import { Marked } from "./AnnotationsPanel";
import { CommandStatus } from "./CommandStatus";
import { EpochChart } from "./EpochChart";
import { FolderField } from "./FolderField";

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
}) {
  const runs = [...(props.runs ?? [])].reverse();
  // Several runs can be open at once, to compare them; until one is opened or closed, the newest is.
  const [opened, setOpened] = useState<ReadonlySet<string> | null>(null);
  const newest = runs[0]?.name;
  const shown = opened ?? new Set(newest ? [newest] : []);
  const toggle = (name: string) => {
    const next = new Set(shown);
    if (!next.delete(name)) next.add(name);
    setOpened(next);
  };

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
            <li key={run.name} className={`run ${isOpen ? "is-open" : ""}`}>
              <button type="button" className="run-bar" onClick={() => toggle(run.name)} aria-expanded={isOpen}>
                <span className="chevron" aria-hidden="true">{isOpen ? "▾" : "▸"}</span>
                <span className="run-name">{run.name}</span>
                <span className={`state-tag state-${run.state}`}>
                  {run.state === "running" && <span className="pulse" aria-hidden="true" />}
                  {STATE_WORDS[run.state]}
                </span>
                <span className="run-note muted">
                  {props.poolLabels && run.labels && run.labels.length < props.poolLabels.length && (
                    <span className="subset-tag" title="trained on these Labels only">{run.labels.join(", ")}</span>
                  )}
                  {run.note}
                </span>
                <span className="run-score" title="mAP50-95 on the test Split">
                  {run.scores ? formatScore(run.scores.map50_95) : ""}
                </span>
              </button>
              {isOpen && props.config && (
                <RunBody summary={run} config={props.config} poolLabels={props.poolLabels} onStarted={props.onStarted} />
              )}
            </li>
          );
        })}
      </ul>
    </>
  );
}

function RunBody(props: { summary: RunSummary; config: Config; poolLabels?: string[]; onStarted: () => void }) {
  const { summary, config } = props;
  const name = summary.name;
  const load = useCallback(async () => {
    const { data, error, response } = await api.GET("/api/runs/{name}", { params: { path: { name } } });
    return data ? { data } : { problem: problemOf(response, error) };
  }, [name]);
  const detail = usePoll<RunDetail>(load, summary.state === "running" ? 5 : 60).data;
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
      {detail && summary.scores && <ScoreTable overall={summary.scores} labels={detail.label_scores} split={summary.split} />}

      <RunActions summary={summary} config={config} onStarted={props.onStarted} />
      <DeleteRun summary={summary} trainedFromIt={detail?.trained_from_it ?? []} onDeleted={props.onStarted} />
    </div>
  );
}

function ScoreTable(props: { overall: Scores; labels: Scores[]; split: string | null }) {
  const rows = [props.overall, ...props.labels];
  return (
    <table className="numbers">
      <caption>Scores on the {props.split ?? "test"} Split</caption>
      <thead>
        <tr>
          <th>Label</th>
          <th className="number">Precision</th>
          <th className="number">Recall</th>
          <th className="number">mAP50</th>
          <th className="number">mAP50-95</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.label} className={row.label === "all" ? "is-total" : ""}>
            <td>{row.label}</td>
            <td className="number">{formatScore(row.precision)}</td>
            <td className="number">{formatScore(row.recall)}</td>
            <td className="number">{formatScore(row.map50)}</td>
            <td className="number">{formatScore(row.map50_95)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function RunActions(props: { summary: RunSummary; config: Config; onStarted: () => void }) {
  const { summary, config } = props;
  const windowsReason = config.windows.reason ?? null;
  const noModel = summary.onnx ? null : "This run has no ONNX model to inspect with";
  const [folder, setFolder] = useState("");
  const [choosing, setChoosing] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [commandId, setCommandId] = useState<string | null>(null);
  const [stopping, setStopping] = useState<string | null>(null);

  const inspect = async (on: "test" | "folder") => {
    setProblem(null);
    const result = await started(
      api.POST("/api/commands/inspect", { body: { run: summary.name, on, folder: on === "folder" ? folder.trim() : null, status: [] } }),
    );
    if (!result.ok) return setProblem(result.detail);
    setCommandId(result.data.id);
    props.onStarted();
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

  const inspectReason = windowsReason ?? noModel;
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
          <div className="button-row">
            <button type="button" className="primary" onClick={() => inspect("test")} disabled={inspectReason !== null} title={inspectReason ?? "The images every run is scored on"}>
              Inspect on the Test reserve
            </button>
            <button type="button" onClick={() => setChoosing(!choosing)} disabled={inspectReason !== null} title={inspectReason ?? undefined} aria-expanded={choosing}>
              Inspect a folder…
            </button>
          </div>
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
      <CommandStatus id={commandId} running="Inspect is open…" done="Inspection closed." onEnd={props.onStarted} />
      <Marked id={commandId} windowsReason={windowsReason} onStarted={props.onStarted} />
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
