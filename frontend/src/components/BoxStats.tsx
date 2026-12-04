import { useEffect, useState } from "react";
import { api, problemOf, type AnnotateState, type BoxStats, type PoolSummary, type SizeSpread } from "../api/client";
import { openHere, useWindows } from "../windows";

const TICKS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000];

/**
 * Box statistics for one Label at a time, shown only in the pulled-out Annotations panel: a button per Label
 * along the bottom, the chosen Label's width × height, Box centres and outliers above them; the first
 * Label's to start with.
 */
export function BoxStatsSection(props: { pool: PoolSummary; onAnnotate: (state: AnnotateState) => void }) {
  const [label, setLabel] = useState<string | null>(props.pool.labels[0] ?? null);
  const count = props.pool.label_counts.find((c) => c.label === label);
  return (
    <section className="box-stats">
      {label !== null && count && (
        // the counts change when Boxes are added or removed: then the statistics are asked for again
        <LabelBoxStats key={label} label={label} version={`${count.boxes}-${count.images}`} onAnnotate={props.onAnnotate} />
      )}
      <div className="label-picker" role="group" aria-label="Box statistics of a Label">
        <span className="muted small">Box sizes of</span>
        {props.pool.labels.map((l) => (
          <button key={l} type="button" aria-pressed={l === label} onClick={() => setLabel(l === label ? null : l)}>
            {l}
          </button>
        ))}
      </div>
    </section>
  );
}

function LabelBoxStats(props: { label: string; version: string; onAnnotate: (state: AnnotateState) => void }) {
  const [stats, setStats] = useState<BoxStats | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const { label, version } = props;

  useEffect(() => {
    let live = true;
    setProblem(null);
    void api.GET("/api/pool/box-stats", { params: { query: { label } } }).then(({ data, error, response }) => {
      if (!live) return;
      if (data) return setStats(data);
      const why = problemOf(response, error);
      setProblem(why.kind === "error" ? why.detail : "signed out: open the link that 'jdas serve' printed");
    });
    return () => {
      live = false;
    };
  }, [label, version]);

  if (problem) return <p className="hint is-problem" role="alert">{problem}</p>;
  if (!stats) return <p className="muted">Reading the image sizes…</p>;
  if (stats.boxes === 0) return <p className="muted">No {label} Boxes yet.</p>;

  const range = sizeRange(stats);
  return (
    <div className="box-stats-label">
      <p className="box-stats-head">
        <b>{label}</b>
        <span className="muted"> {stats.boxes.toLocaleString()} Boxes · median {px(stats.size.median)} px · w/h {stats.median_aspect.toFixed(2)}</span>
        {stats.images_unread > 0 && <span className="muted small"> · {stats.images_unread} images could not be read</span>}
      </p>
      <div className="box-stats-charts">
        <figure>
          <figcaption>Width × height, px (log)</figcaption>
          <Scatter stats={stats} range={range} />
        </figure>
        <figure>
          <figcaption>Where Box centres sit</figcaption>
          <Centres stats={stats} />
        </figure>
        <Outliers stats={stats} onAnnotate={props.onAnnotate} />
      </div>
    </div>
  );
}

/** A small box plot of Box size √(w·h) on a log axis: p5–p95 whiskers, p25–p75 box, the median. */
export function SizeStrip(props: { label: string; size: SizeSpread; range: [number, number]; width?: number }) {
  const W = props.width ?? 120;
  const x = (v: number) => 3 + logShare(v, props.range) * (W - 6);
  const { p5, p25, median, p75, p95 } = props.size;
  const tip = `${props.label} Box size √(w·h): p5 ${px(p5)} · p25 ${px(p25)} · median ${px(median)} · p75 ${px(p75)} · p95 ${px(p95)} px`;
  return (
    <svg className="size-strip" width={W} height={16} role="img" aria-label={tip}>
      <title>{tip}</title>
      <line className="whisker" x1={x(p5)} x2={x(p95)} y1={8} y2={8} />
      <rect className="iqr" x={x(p25)} y={3} width={Math.max(2, x(p75) - x(p25))} height={10} rx={2} />
      <line className="median" x1={x(median)} x2={x(median)} y1={1} y2={15} />
    </svg>
  );
}

/** One log axis for every Label's strip, from the smallest p5 to the largest p95, out to 1-2-5 steps. */
export function spreadRange(sizes: SizeSpread[]): [number, number] {
  return niceRange(Math.min(...sizes.map((s) => s.p5)), Math.max(...sizes.map((s) => s.p95)));
}

const SIDE = 220; // the plot's square
const LEFT = 40;
const BOTTOM = 22;
const TOP = 6;

function Scatter({ stats, range }: { stats: BoxStats; range: [number, number] }) {
  const xs = (v: number) => LEFT + logShare(v, range) * SIDE;
  const y = (v: number) => TOP + SIDE - logShare(v, range) * SIDE;
  const [lo, hi] = range;
  const clamp = (v: number) => Math.min(Math.max(v, lo), hi);
  const ticks = ticksFor(lo, hi);
  return (
    <svg className="box-chart" width={LEFT + SIDE + 8} height={TOP + SIDE + BOTTOM} role="img"
      aria-label={`Width against height of ${stats.boxes} ${stats.label} Boxes, in pixels`}>
      {ticks.map((t) => (
        <g key={t}>
          <line className="grid" x1={xs(t)} x2={xs(t)} y1={TOP} y2={TOP + SIDE} />
          <text className="tick" x={xs(t)} y={TOP + SIDE + 14} textAnchor="middle">{t}</text>
          <line className="grid" x1={LEFT} x2={LEFT + SIDE} y1={y(t)} y2={y(t)} />
          <text className="tick" x={LEFT - 5} y={y(t) + 4} textAnchor="end">{t}</text>
        </g>
      ))}
      {([[1, "1:1"], [2, "2:1"], [0.5, "1:2"]] as const).map(([ratio, name]) => {
        // h = w / ratio, from where it enters the square to where it leaves
        const a = Math.max(lo, lo * ratio);
        const b = Math.min(hi, hi * ratio);
        if (a >= b) return null;
        return (
          <g key={name}>
            <line className="ref" x1={xs(a)} y1={y(a / ratio)} x2={xs(b)} y2={y(b / ratio)} />
            <text className="tick" x={xs(b) - 0.12 * SIDE + (ratio >= 1 ? 6 : -6)} y={y(b / ratio) + 0.12 * SIDE + (ratio >= 1 ? 10 : -4)}
              textAnchor={ratio >= 1 ? "start" : "end"}>{name}</text>
          </g>
        );
      })}
      {stats.points.map((p, i) => (
        <circle key={i} className="dot" cx={xs(clamp(p.w))} cy={y(clamp(p.h))} r={2.5}>
          <title>{`${p.image} · ${px(p.w)} × ${px(p.h)} px`}</title>
        </circle>
      ))}
      {stats.every > 1 && (
        <text className="tick" x={LEFT + SIDE} y={TOP + 10} textAnchor="end">every {stats.every}th Box shown</text>
      )}
    </svg>
  );
}

function Centres({ stats }: { stats: BoxStats }) {
  const n = stats.centres.length;
  const cell = SIDE / n;
  const top = Math.max(1, ...stats.centres.flat());
  return (
    <svg className="box-chart" width={SIDE + 8} height={TOP + SIDE + BOTTOM} role="img"
      aria-label={`Where the centres of ${stats.boxes} ${stats.label} Boxes sit in the image`}>
      <rect className="frame" x={4} y={TOP} width={SIDE} height={SIDE} />
      {stats.centres.map((row, r) =>
        row.map((v, c) =>
          v === 0 ? null : (
            <rect key={`${r}-${c}`} className="cell" x={4 + c * cell + 0.5} y={TOP + r * cell + 0.5} width={cell - 1} height={cell - 1}
              rx={1} opacity={0.12 + (0.88 * v) / top}>
              <title>{`${v.toLocaleString()} Box centres here (${((100 * v) / stats.boxes).toFixed(1)}%)`}</title>
            </rect>
          ),
        ),
      )}
      <text className="tick" x={4 + SIDE / 2} y={TOP + SIDE + 14} textAnchor="middle">the image, squashed square</text>
    </svg>
  );
}

function Outliers({ stats, onAnnotate }: { stats: BoxStats; onAnnotate: (state: AnnotateState) => void }) {
  const windows = useWindows();
  const [problem, setProblem] = useState<string | null>(null);
  const images = stats.images_to_redo;

  const annotate = async () => {
    setProblem(null);
    const body = { add_labels: [], redo: images, only_labels: [] };
    const result = await openHere(windows.inWindow, () => api.POST("/api/annotate", { body }),
      () => api.POST("/api/commands/annotate", { body: { ...body, remote: false } }));
    if (!result.ok) return setProblem(result.detail);
    if ("window" in result.data) return windows.onWindow(result.data.window);
    onAnnotate(result.data.view); // over the Dashboard (ADR 0047)
  };

  return (
    <figure className="box-outliers">
      <figcaption>
        Outliers {stats.outliers_total.toLocaleString()}
        {stats.duplicates > 0 && <span className="muted"> · {stats.duplicates.toLocaleString()} drawn twice</span>}
      </figcaption>
      {stats.outliers_total === 0 ? (
        <p className="muted small">None: every {stats.label} Box is near the usual size and shape.</p>
      ) : (
        <>
          <ul className="outlier-list">
            {stats.outliers.map((o) => (
              <li key={`${o.image}-${o.index}`}>
                <span className="outlier-image" title={o.image}>{o.image}</span>
                <span className="muted"> #{o.index} · {px(o.w)} × {px(o.h)} px · {o.why}</span>
              </li>
            ))}
            {stats.outliers_total > stats.outliers.length && (
              <li className="muted">and {(stats.outliers_total - stats.outliers.length).toLocaleString()} more</li>
            )}
          </ul>
          <button type="button" onClick={annotate}
            title="Annotate opens with just these images, to fix or remove the outlying Boxes">
            Annotate the {images.length.toLocaleString()} image{images.length === 1 ? "" : "s"} with outliers
          </button>
          {problem && <p className="hint is-problem" role="alert">{problem}</p>}
        </>
      )}
    </figure>
  );
}

/** The scatter's log axis, from the smallest side to the largest, out to 1-2-5 steps. */
export function sizeRange(stats: BoxStats): [number, number] {
  const sides = stats.points.flatMap((p) => [p.w, p.h]);
  return niceRange(Math.min(stats.size.p5, ...sides), Math.max(stats.size.p95, ...sides));
}

function niceRange(lo: number, hi: number): [number, number] {
  return [Math.max(...TICKS.filter((t) => t <= lo), TICKS[0]!), Math.min(...TICKS.filter((t) => t >= hi), TICKS.at(-1)!)];
}

/** 1-2-5 ticks for a short log axis, powers of ten for a long one, so the numbers do not collide. */
export function ticksFor(lo: number, hi: number): number[] {
  return TICKS.filter((t) => lo <= t && t <= hi && (hi / lo <= 100 || String(t).startsWith("1")));
}

function logShare(v: number, [lo, hi]: [number, number]): number {
  return (Math.log(Math.min(Math.max(v, lo), hi)) - Math.log(lo)) / (Math.log(hi) - Math.log(lo));
}

export function px(v: number): string {
  return v >= 10 ? Math.round(v).toLocaleString() : v.toFixed(1);
}
