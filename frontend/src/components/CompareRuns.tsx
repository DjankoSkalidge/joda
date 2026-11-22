import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { api, problemOf, type RunDetail, type RunSummary, type RunTest, type Scores } from "../api/client";
import { formatDuration, formatScore, formatWhen } from "../numbers";
import { usePoll } from "../usePoll";
import { onCurrentReserve, TestAgain, testSetName } from "./TestRuns";

/** More lines than this on one chart can no longer be told apart by color. */
export const MOST_COMPARED = 6;

const STATE_WORDS: Record<RunSummary["state"], string> = {
  running: "running",
  finished: "finished",
  stopped: "stopped",
  failed: "failed",
  crashed: "crashed",
};

/** The Compare runs button at the bottom of the Models panel: pick runs, then see them side by side. */
export function CompareRuns(props: { runs: RunSummary[]; poolLabels?: string[] }) {
  const { runs } = props;
  const [picking, setPicking] = useState(false);
  const [compared, setCompared] = useState<string[] | null>(null);
  const tooFew = runs.length < 2 ? "Compare needs at least two Training runs" : null;

  return (
    <div className="compare-start">
      <button type="button" onClick={() => setPicking(true)} disabled={tooFew !== null} title={tooFew ?? "Pick runs to see side by side"}>
        Compare runs
      </button>
      <PickRuns
        open={picking}
        runs={runs}
        onClose={() => setPicking(false)}
        onConfirm={(names) => {
          setPicking(false);
          // newest first, as in the list; each run keeps its color for as long as the comparison is open
          setCompared(runs.map((r) => r.name).filter((name) => names.has(name)));
        }}
      />
      {compared && <Comparison names={compared} poolLabels={props.poolLabels} onClose={() => setCompared(null)} />}
    </div>
  );
}

/** A modal <dialog>; Escape closes it alone, not the Models panel behind it too. */
function Modal(props: { open: boolean; className: string; labelledBy: string; onClose: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    if (props.open && !element.open) element.showModal();
    if (!props.open && element.open) element.close();
  }, [props.open]);
  return (
    <dialog
      ref={dialog}
      className={props.className}
      aria-labelledby={props.labelledBy}
      onClose={props.onClose}
      onKeyDown={(event) => {
        if (event.key === "Escape") event.stopPropagation(); // the dialog closes itself; the panel stays
      }}
      onClick={(event) => {
        if (event.target === dialog.current) props.onClose(); // a click on the blur around it
      }}
    >
      {props.children}
    </dialog>
  );
}

function PickRuns(props: { open: boolean; runs: RunSummary[]; onClose: () => void; onConfirm: (names: Set<string>) => void }) {
  const [picked, setPicked] = useState<ReadonlySet<string>>(new Set());
  const full = picked.size >= MOST_COMPARED;
  const toggle = (name: string) => {
    const next = new Set(picked);
    if (!next.delete(name)) next.add(name);
    setPicked(next);
  };

  return (
    <Modal open={props.open} className="pick-dialog" labelledBy="pick-title" onClose={props.onClose}>
      <form
        className="form"
        onSubmit={(event) => {
          event.preventDefault();
          props.onConfirm(new Set(picked));
        }}
      >
        <header className="overlay-head">
          <h2 id="pick-title">Compare runs</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
        <p className="hint">Tick two to {MOST_COMPARED} runs.</p>
        <ul className="pick-list">
          {props.runs.map((run) => {
            const checked = picked.has(run.name);
            return (
              <li key={run.name}>
                <label className={`pick-row ${checked ? "is-picked" : ""}`}>
                  <input type="checkbox" checked={checked} disabled={!checked && full} onChange={() => toggle(run.name)} />
                  <span className="run-name">{run.name}</span>
                  <span className={`state-tag state-${run.state}`}>{STATE_WORDS[run.state]}</span>
                  <span className="muted small pick-when">{formatWhen(run.date)}</span>
                  <span className="run-score" title="mAP50-95 on the test Split">{run.scores ? formatScore(run.scores.map50_95) : "–"}</span>
                </label>
              </li>
            );
          })}
        </ul>
        {full && <p className="hint">At most {MOST_COMPARED} runs at once.</p>}
        <div className="button-row end">
          <button type="button" className="ghost" onClick={props.onClose}>Cancel</button>
          <button type="submit" className="primary" disabled={picked.size < 2}>
            {picked.size < 2 ? "Compare" : `Compare ${picked.size} runs`}
          </button>
        </div>
      </form>
    </Modal>
  );
}

/** A run, its color, and the test its scores come from: on the newest test set all the runs share, if any. */
type Compared = { detail: RunDetail; color: string; test: RunTest | null };

/** Each run's test on the newest test set they all have a test on; without one, each run's newest test. */
function pickTests(details: RunDetail[]): (RunTest | null)[] {
  const fingerprints = new Set(details[0]?.tests.map((t) => t.test_fingerprint).filter((f) => f !== null));
  const shared = [...fingerprints].filter((f) => details.every((d) => d.tests.some((t) => t.test_fingerprint === f)));
  const when = (f: string | null) =>
    Math.max(...details.flatMap((d) => d.tests.filter((t) => t.test_fingerprint === f).map((t) => Date.parse(t.date ?? "") || 0)));
  const newest = shared.sort((a, b) => when(b) - when(a))[0];
  return details.map((d) => (newest ? [...d.tests].reverse().find((t) => t.test_fingerprint === newest) : d.tests.at(-1)) ?? null);
}

function Comparison(props: { names: string[]; poolLabels?: string[]; onClose: () => void }) {
  const { names } = props;
  const load = useCallback(async () => {
    const answers = await Promise.all(
      names.map((name) => api.GET("/api/runs/{name}", { params: { path: { name } } })),
    );
    const failed = answers.find((a) => !a.data);
    if (failed) return { problem: problemOf(failed.response, failed.error) };
    return { data: answers.map((a) => a.data as RunDetail) };
  }, [names]);
  const [anyRunning, setAnyRunning] = useState(false);
  const polled = usePoll<RunDetail[]>(load, anyRunning ? 5 : 60);
  useEffect(() => setAnyRunning(!!polled.data?.some((d) => d.state === "running" || d.testing)), [polled.data]);
  const details = polled.data ?? [];
  const tests = pickTests(details);
  const runs: Compared[] = details.map((detail, i) => ({ detail, color: `var(--series-${i + 1})`, test: tests[i] ?? null }));

  return (
    <Modal open className="compare-dialog" labelledBy="compare-title" onClose={props.onClose}>
      <header className="overlay-head compare-head">
        <h2 id="compare-title">Comparing {names.length} runs</h2>
        <button type="button" className="ghost compare-close" onClick={props.onClose} aria-label="Close">✕</button>
      </header>
      <div className="compare-body">
        {polled.problem && (
          <p className="notice is-problem">
            {polled.problem.kind === "signed-out" ? "Not signed in: open the link that 'jdas serve' printed." : polled.problem.detail}
          </p>
        )}
        {!polled.data && !polled.problem && <p className="muted">Loading…</p>}
        {runs.length > 0 && (
          <>
            <Legend runs={runs} />
            <section>
              <h3>Test scores</h3>
              <TestScores runs={runs} onTested={polled.refresh} />
            </section>
            <section>
              <h3>mAP50-95 per Label</h3>
              <LabelScores runs={runs} />
            </section>
            <section>
              <h3>Learning curves</h3>
              <CurveChart runs={runs} />
              <p className="hint">
                mAP50-95 on val after each epoch. Each run draws its own val Split, so compare the shapes of the
                curves (how fast they rise, where they peak, whether they collapse), not small gaps between them.
              </p>
            </section>
            <section>
              <h3>What differed</h3>
              <Differences runs={runs} poolLabels={props.poolLabels} />
            </section>
          </>
        )}
      </div>
    </Modal>
  );
}

function Swatch({ color }: { color: string }) {
  return <span className="swatch" style={{ background: color }} aria-hidden="true" />;
}

function RunHead({ run }: { run: Compared }) {
  return (
    <th scope="col" className="number">
      <span className="run-head"><Swatch color={run.color} />{run.detail.name}</span>
    </th>
  );
}

function Legend({ runs }: { runs: Compared[] }) {
  return (
    <ul className="compare-legend">
      {runs.map((run) => (
        <li key={run.detail.name}>
          <Swatch color={run.color} />
          <strong>{run.detail.name}</strong>
          <span className={`state-tag state-${run.detail.state}`}>{STATE_WORDS[run.detail.state]}</span>
          {run.detail.note && <span className="muted">{run.detail.note}</span>}
        </li>
      ))}
    </ul>
  );
}

/** Runs by test fingerprint: scores compare directly only within one group (ADR 0008). */
function fingerprintGroups(runs: Compared[]): Map<string, string> {
  const letters = new Map<string, string>();
  const groupOf = new Map<string, string>();
  for (const run of runs) {
    if (!run.test) continue;
    const key = `${run.test.split ?? "test"}:${run.test.test_fingerprint ?? run.detail.name}`;
    if (!letters.has(key)) letters.set(key, String.fromCharCode(65 + letters.size));
    groupOf.set(run.detail.name, letters.get(key) as string);
  }
  return groupOf;
}

/** The highest value per group, so the best mark never crosses test sets. */
function bestPerGroup(runs: Compared[], groups: Map<string, string>, value: (run: Compared) => number | null): Set<string> {
  const best = new Map<string, number>();
  for (const run of runs) {
    const v = value(run);
    const group = groups.get(run.detail.name);
    if (v === null || group === undefined) continue;
    best.set(group, Math.max(best.get(group) ?? -Infinity, v));
  }
  const winners = new Set<string>();
  const sizes = new Map<string, number>();
  for (const group of groups.values()) sizes.set(group, (sizes.get(group) ?? 0) + 1);
  for (const run of runs) {
    const v = value(run);
    const group = groups.get(run.detail.name);
    if (v !== null && group !== undefined && (sizes.get(group) ?? 0) > 1 && v === best.get(group)) winners.add(run.detail.name);
  }
  return winners;
}

const SCORE_ROWS: { key: keyof Pick<Scores, "map50_95" | "map50" | "f1" | "precision" | "recall">; title: string }[] = [
  { key: "map50_95", title: "mAP50-95" },
  { key: "map50", title: "mAP50" },
  { key: "f1", title: "F1" },
  { key: "precision", title: "Precision" },
  { key: "recall", title: "Recall" },
];

function TestScores({ runs, onTested }: { runs: Compared[]; onTested: () => void }) {
  const groups = fingerprintGroups(runs);
  const distinct = new Set(groups.values()).size;
  const unscored = runs.filter((r) => !r.test).map((r) => r.detail.name);
  const onVal = runs.filter((r) => r.test?.split === "val").map((r) => r.detail.name);
  const labelSets = new Set(runs.map((r) => JSON.stringify([...(r.detail.labels ?? [])].sort())));
  // Runs whose newest test is not on the current Test reserve (or has no threshold yet): jdas test fixes that.
  const behind = runs.filter((r) => r.detail.current_fingerprint && r.detail.tests.length > 0 && !onCurrentReserve(r.detail));
  const busy = runs.find((r) => r.detail.state === "running" || r.detail.testing);
  return (
    <>
      {distinct > 1 && labelSets.size > 1 && (
        <p className="notice">
          These runs trained on different Label sets, so jdas cannot tell whether they were tested on the same images
          (a test Split's fingerprint includes its Labels). Their overall scores do not compare, and nothing is marked
          best across groups ({groupList(groups)}). The mAP50-95 of a Label they share does compare when "Tested on"
          shows the same Test reserve for both.
        </p>
      )}
      {distinct > 1 && labelSets.size === 1 && (
        <p className="notice">
          These runs were tested on {distinct} different test Splits (the Pool's Test reserve changed in between), so
          their scores are only directly comparable within one group: {groupList(groups)}. The best value is marked per
          group.
        </p>
      )}
      {distinct > 1 && behind.length > 0 && (
        <TestAgain
          runs={behind.map((r) => r.detail.name)}
          label={`Test ${behind.length === 1 ? behind[0]?.detail.name : `these ${behind.length} runs`} on the current Test reserve`}
          disabled={busy ? `${busy.detail.name} is ${busy.detail.testing ? "being tested" : "training"}; wait for it` : null}
          onEnd={onTested}
        />
      )}
      {onVal.length > 0 && (
        <p className="notice">{onVal.join(", ")} had no test Split and {onVal.length === 1 ? "was" : "were"} scored on val instead.</p>
      )}
      <div className="table-scroll">
        <table className="numbers compare-table">
          <thead>
            <tr>
              <th scope="col">Score</th>
              {runs.map((run) => <RunHead key={run.detail.name} run={run} />)}
            </tr>
            {distinct > 1 && (
              <tr className="group-row">
                <th scope="row">Test set</th>
                {runs.map((run) => <td key={run.detail.name} className="number">{groups.get(run.detail.name) ?? "–"}</td>)}
              </tr>
            )}
            {runs.some((r) => r.test) && (
              <tr className="group-row setting-row">
                <th scope="row">Tested on</th>
                {runs.map((run) => <td key={run.detail.name} className="number">{run.test ? testSetName(run.test) : "–"}</td>)}
              </tr>
            )}
          </thead>
          <tbody>
            {SCORE_ROWS.map((row) => {
              const winners = bestPerGroup(runs, groups, (r) => r.test?.scores[row.key] ?? null);
              return (
                <tr key={row.key} className={row.key === "map50_95" ? "is-total" : ""}>
                  <th scope="row">{row.title}</th>
                  {runs.map((run) => (
                    <td key={run.detail.name} className={`number ${winners.has(run.detail.name) ? "is-best" : ""}`}>
                      {formatScore(run.test?.scores[row.key])}
                    </td>
                  ))}
                </tr>
              );
            })}
            <tr className="setting-row">
              <th scope="row" title="Where F1 was best; precision, recall and F1 are measured there. It is a setting, not a score: higher is not better.">
                at Confidence threshold
              </th>
              {runs.map((run) => (
                <td key={run.detail.name} className="number">
                  {run.test?.confidence == null ? "–" : run.test.confidence.toFixed(2)}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      {unscored.length > 0 && <p className="hint">{unscored.join(", ")}: not tested (yet), so no scores.</p>}
      <p className="hint">
        mAP does not depend on a Confidence threshold. Precision, recall and F1 do: each run's are measured at its own
        best threshold, which is also where inspect starts. A threshold does not carry over from one model to another,
        least of all between families. "–" for F1 or the threshold: tested before they were recorded.
      </p>
    </>
  );
}

function groupList(groups: Map<string, string>): string {
  const members = new Map<string, string[]>();
  for (const [name, group] of groups) members.set(group, [...(members.get(group) ?? []), name]);
  return [...members].map(([group, names]) => `${group} (${names.join(", ")})`).join(", ");
}

function LabelScores({ runs }: { runs: Compared[] }) {
  const labels: string[] = [];
  for (const run of runs) for (const s of run.test?.label_scores ?? []) if (!labels.includes(s.label)) labels.push(s.label);
  if (labels.length === 0) return <p className="muted small">None of these runs has scores per Label yet.</p>;
  const groups = fingerprintGroups(runs);
  return (
    <div className="table-scroll">
      <table className="numbers compare-table">
        <thead>
          <tr>
            <th scope="col">Label</th>
            {runs.map((run) => <RunHead key={run.detail.name} run={run} />)}
          </tr>
        </thead>
        <tbody>
          {labels.map((label) => {
            const of = (run: Compared) => run.test?.label_scores.find((s) => s.label === label)?.map50_95 ?? null;
            const winners = bestPerGroup(runs, groups, of);
            return (
              <tr key={label}>
                <th scope="row">{label}</th>
                {runs.map((run) => (
                  <td key={run.detail.name} className={`number ${winners.has(run.detail.name) ? "is-best" : ""}`}>
                    {formatScore(of(run))}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const W = 800;
const H = 260;
const PAD = 8;
/** Direct labels at the line ends only up to this many lines; the legend names the rest. */
const MOST_DIRECT_LABELS = 4;

/** One line per run, val mAP50-95 per epoch, with a crosshair that reads every run's value at that epoch. */
function CurveChart({ runs }: { runs: Compared[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const series = runs.map((run) => ({ run, points: run.detail.epochs.filter((e) => e.map50_95 !== null) }));
  const all = series.flatMap((s) => s.points);
  if (all.length < 2) return <p className="muted small">No run has two epochs yet.</p>;

  const firstEpoch = Math.min(...all.map((p) => p.epoch));
  const lastEpoch = Math.max(firstEpoch + 1, ...all.map((p) => p.epoch));
  const top = Math.max(0.05, ...all.map((p) => p.map50_95 ?? 0));
  const x = (epoch: number) => PAD + ((epoch - firstEpoch) / (lastEpoch - firstEpoch)) * (W - 2 * PAD);
  const y = (value: number) => H - PAD - (value / top) * (H - 2 * PAD);
  const pathOf = (points: typeof all) => {
    let d = "";
    let previous: number | null = null;
    for (const p of points) {
      // a missing epoch (a diverged row) breaks the line instead of bridging it
      d += `${previous !== null && p.epoch === previous + 1 ? "L" : "M"}${x(p.epoch).toFixed(1)},${y(p.map50_95 ?? 0).toFixed(1)} `;
      previous = p.epoch;
    }
    return d;
  };

  const onMove = (event: React.PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const epoch = firstEpoch + ((event.clientX - box.left) / box.width) * (lastEpoch - firstEpoch);
    setHover(Math.min(lastEpoch, Math.max(firstEpoch, Math.round(epoch))));
  };

  // Line-end labels, pushed apart so they never overlap (in % of the plot's height).
  const ends = series
    .flatMap((s) => {
      const last = s.points.at(-1);
      return last ? [{ run: s.run, top: (y(last.map50_95 ?? 0) / H) * 100 }] : [];
    })
    .sort((a, b) => a.top - b.top);
  ends.forEach((end, i) => {
    const above = ends[i - 1];
    if (above) end.top = Math.max(end.top, above.top + 9);
  });
  const direct = runs.length <= MOST_DIRECT_LABELS;

  const at = hover === null ? [] : series.map((s) => ({ run: s.run, point: s.points.find((p) => p.epoch === hover) ?? null }));
  const tipLeft = hover === null ? 0 : (x(hover) / W) * 100;

  return (
    <figure className="curve-chart">
      <div className={`chart-box ${direct ? "has-ends" : ""}`}>
        <span className="axis-y">{formatScore(top)}</span>
        <span className="axis-y axis-y-zero">0</span>
        <div className="plot">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            preserveAspectRatio="none"
            onPointerMove={onMove}
            onPointerLeave={() => setHover(null)}
            role="img"
            aria-label={`mAP50-95 on val per epoch for ${runs.map((r) => r.detail.name).join(", ")}`}
          >
            <line className="grid" x1={0} x2={W} y1={y(0)} y2={y(0)} />
            <line className="grid" x1={0} x2={W} y1={y(top / 2)} y2={y(top / 2)} />
            <line className="grid" x1={0} x2={W} y1={y(top)} y2={y(top)} />
            {series.map((s) => (
              <path key={s.run.detail.name} className="curve" d={pathOf(s.points)} style={{ stroke: s.run.color }} vectorEffect="non-scaling-stroke" />
            ))}
            {hover !== null && (
              <line className="crosshair" x1={x(hover)} x2={x(hover)} y1={0} y2={H} vectorEffect="non-scaling-stroke" />
            )}
          </svg>
          {at.map(({ run, point }) =>
            point ? (
              <span
                key={run.detail.name}
                className="chart-dot"
                style={{ left: `${(x(point.epoch) / W) * 100}%`, top: `${(y(point.map50_95 ?? 0) / H) * 100}%`, background: run.color }}
              />
            ) : null,
          )}
          {direct &&
            ends.map((end) => (
              <span key={end.run.detail.name} className="line-end" style={{ top: `${end.top}%` }}>
                <Swatch color={end.run.color} />
                {end.run.detail.name}
              </span>
            ))}
          {hover !== null && (
            <div className={`curve-tip ${tipLeft > 60 ? "is-left" : ""}`} style={{ left: `${tipLeft}%` }}>
              <strong>epoch {hover}</strong>
              {at.map(({ run, point }) => (
                <span key={run.detail.name} className="curve-tip-row">
                  <Swatch color={run.color} />
                  <span>{run.detail.name}</span>
                  <span className="number">{point ? formatScore(point.map50_95) : "–"}</span>
                </span>
              ))}
            </div>
          )}
        </div>
        <div className="axis-x">
          <span>epoch {firstEpoch}</span>
          <span>{lastEpoch}</span>
        </div>
      </div>
    </figure>
  );
}

/** The best epoch on val: where the run's best.pt comes from. */
function bestEpoch(detail: RunDetail): { epoch: number; value: number } | null {
  let best: { epoch: number; value: number } | null = null;
  for (const e of detail.epochs) if (e.map50_95 !== null && (!best || e.map50_95 > best.value)) best = { epoch: e.epoch, value: e.map50_95 };
  return best;
}

function epochsText(detail: RunDetail): string {
  const done = detail.epochs.length;
  const planned = typeof detail.settings?.epochs === "number" ? detail.settings.epochs : null;
  if (planned === null) return `${done}`;
  const why =
    detail.state === "running" ? " so far"
    : detail.state === "finished" && done < planned ? " (stopped early: no better val score for a while)"
    : detail.state === "stopped" && done < planned ? " (stopped)"
    : "";
  return `${done} of ${planned}${why}`;
}

function Differences({ runs, poolLabels }: { runs: Compared[]; poolLabels?: string[] }) {
  const rows: { title: string; values: ReactNode[] }[] = [
    { title: "Model", values: runs.map((r) => <>{r.detail.model ?? "–"} {r.detail.family && <span className="muted">({r.detail.family})</span>}</>) },
    { title: "Started", values: runs.map((r) => formatWhen(r.detail.date) || "–") },
    { title: "Took", values: runs.map((r) => (r.detail.date ? `${formatDuration(r.detail.date, r.detail.ended)}${r.detail.ended ? "" : " so far"}` : "–")) },
    { title: "Epochs", values: runs.map((r) => epochsText(r.detail)) },
    {
      title: "Best epoch (val)",
      values: runs.map((r) => {
        const best = bestEpoch(r.detail);
        return best ? `${best.epoch} · ${formatScore(best.value)}` : "–";
      }),
    },
    {
      title: "Labels",
      values: runs.map((r) =>
        r.detail.labels ? (
          <>
            {r.detail.labels.join(", ")}
            {poolLabels && r.detail.labels.length < poolLabels.length && <span className="muted"> (of {poolLabels.length})</span>}
          </>
        ) : "–",
      ),
    },
    ...(["train", "val", "test"] as const).map((split) => ({
      title: `${split} images`,
      values: runs.map((r) => r.detail.split_counts?.[split]?.toLocaleString() ?? "–"),
    })),
  ];

  // Only the settings that differ: the same value everywhere says nothing about why the scores differ.
  const keys: string[] = [];
  for (const r of runs) for (const key of Object.keys(r.detail.settings ?? {})) if (!keys.includes(key)) keys.push(key);
  const differing = keys.filter((key) => new Set(runs.map((r) => JSON.stringify(r.detail.settings?.[key] ?? null))).size > 1);
  for (const key of differing) {
    rows.push({ title: key, values: runs.map((r) => (r.detail.settings?.[key] ?? <span className="muted">not set</span>) as ReactNode) });
  }

  return (
    <>
      <div className="table-scroll">
        <table className="numbers compare-table">
          <thead>
            <tr>
              <th scope="col" />
              {runs.map((run) => <RunHead key={run.detail.name} run={run} />)}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.title}>
                <th scope="row">{row.title}</th>
                {row.values.map((value, i) => (
                  <td key={runs[i]?.detail.name ?? i} className="number">{typeof value === "boolean" ? String(value) : value}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="hint">
        {differing.length === 0
          ? "Every training setting was the same."
          : `Settings that differ: ${differing.join(", ")}; the others were the same for every run. "Not set" means Ultralytics chose it itself.`}
      </p>
    </>
  );
}
