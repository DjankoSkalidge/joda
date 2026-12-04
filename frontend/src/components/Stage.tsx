import type { PoolSummary, RunSummary } from "../api/client";
import { annotatedShare, formatPercent } from "../numbers";
import { useState } from "react";
import { boxSlices, poolSlices, shadeOf, sliceMiddles, slicePaths, type Slice } from "../pie";
import type { Upload } from "./UploadDrop";

export type Circle = "pool" | "annotations" | "models";

type Lead = {
  label: string;
  onClick: () => void;
  disabled?: string | null;
  busy?: string | null;
  /** The Nudge, or another reason to press the button now: shown under it, and the button stands out. */
  invite?: { note: string; title: string } | null;
};

/**
 * The three hexagons, Pool → Annotations → Models, with Annotations lower than the other two.
 * Between two hexagons is the button that starts the step into the next one, with an arrow from
 * one to the other; Add to Pool, which has nothing before it, points into the Pool from above, and
 * Export, which has nothing after it, points out of Models to the right.
 */
export function Stage(props: {
  pool?: PoolSummary;
  runs?: RunSummary[];
  onOpen: (circle: Circle) => void;
  addToPool: Lead;
  annotate: Lead;
  train: Lead;
  /** Sort Boxes, from Annotations back into Annotations: once a Label has an Attribute (ADR 0050). */
  sort?: Lead | null;
  /** Export, out of Models to the right: a Quantized model of a run (ADR 0048). */
  export?: Lead | null;
  /** Inspect, above the step between Pool and Models: where every Inspection starts. */
  inspect?: Lead | null;
  /** Dropping one photo or video on the Pool hexagon adds it (ADR 0019). */
  upload?: Upload;
}) {
  const { pool, runs, onOpen } = props;
  const share = pool ? annotatedShare(pool) : null;
  const latest = (runs ?? []).slice(-4).reverse();

  return (
    <section className="stage" aria-label="The Project's steps">
      <div className="stage-cell cell-pool">
        <Link lead={props.addToPool} tone="pool" direction="into" />
        <Hexagon
          tone="pool"
          onOpen={onOpen}
          pie={pool && { slices: poolSlices(pool), unit: "images" }}
          upload={props.upload}
        >
          <span className="hex-name">Pool</span>
          {props.upload?.hovering ? (
            <span className="hex-stats">
              <span className="small">
                {props.upload.busy ? `${props.upload.busy}; drop it once that has ended` : "Drop to add it to the Pool"}
              </span>
            </span>
          ) : pool ? (
            <span className="hex-stats">
              <span className="big">{pool.images.total.toLocaleString()}</span>
              <span>images</span>
              <span className="small">
                {pool.images.unannotated.toLocaleString()} to annotate · {pool.images.discarded} discarded
              </span>
            </span>
          ) : (
            <span className="hex-stats small">…</span>
          )}
        </Hexagon>
      </div>

      <Link lead={props.annotate} tone="annotations" direction="down" />

      <div className="stage-cell cell-annotations">
        {props.inspect && <InspectButton lead={props.inspect} />}
        <Hexagon
          tone="annotations"
          onOpen={onOpen}
          pie={pool && { slices: boxSlices(pool), unit: "Boxes" }}
        >
          <span className="hex-name">Annotations</span>
          <span className="hex-stats">
            <span className="huge">{share === null ? "–" : formatPercent(share)}</span>
            <span className="small">annotated for every Label</span>
          </span>
        </Hexagon>
        {props.sort && <Link lead={props.sort} tone="annotations" direction="loop" />}
      </div>

      <Link lead={props.train} tone="models" direction="up" />

      <div className="stage-cell cell-models">
        <Hexagon tone="models" onOpen={onOpen}>
          <span className="hex-name">Models</span>
          {latest.length === 0 ? (
            <span className="hex-stats small">no Training runs yet</span>
          ) : (
            <span className="run-chips">
              {latest.map((run) => (
                <span key={run.name} className={`run-chip state-${run.state}`}>
                  {run.state === "running" && <span className="pulse" aria-hidden="true" />}
                  {run.name}
                </span>
              ))}
            </span>
          )}
        </Hexagon>
        {props.export && <Link lead={props.export} tone="models" direction="out" />}
      </div>
    </section>
  );
}

// A flat-topped hexagon in a 100 × 87 box (the height of a regular hexagon 100 wide).
const HEXAGON = "25,1.5 75,1.5 98.5,43.5 75,85.5 25,85.5 1.5,43.5";

type Pie = { slices: Slice[]; unit: string };

// The hexagon's middle, in its 100 × 87 box; wedges reach past the corners and are clipped to it.
const MIDDLE = { x: 50, y: 43.5 };
const WEDGE_REACH = 60;
const LABEL_REACH = 27;
/** Below this share a wedge is too thin for its name; hovering over it still shows name and count. */
const LABEL_SHARE = 0.06;

/**
 * A hexagon; one with a `pie` grows on hover and turns into the pie itself: a wedge per slice,
 * each named on it with its share, its count shown while the pointer is over it.
 */
function Hexagon(props: {
  tone: Circle;
  onOpen: (circle: Circle) => void;
  pie?: Pie;
  upload?: Upload;
  children: React.ReactNode;
}) {
  const { tone, upload } = props;
  const pie = props.pie && props.pie.slices.length > 0 ? props.pie : undefined;
  return (
    <button
      type="button"
      className={`hex hex-${tone} ${pie ? "has-pie" : ""}${upload?.hovering ? " is-drop-target" : ""}`}
      onClick={() => props.onOpen(tone)}
      title={upload ? "Drop one photo or video here to add it to the Pool" : undefined}
      {...upload?.dropHandlers}
    >
      <svg className="hex-shape" viewBox="0 0 100 87" preserveAspectRatio="none" aria-hidden="true">
        <defs>
          <radialGradient id={`hex-fill-${tone}`} cx="38%" cy="30%" r="75%">
            <stop offset="0%" className="hex-fill-light" />
            <stop offset="100%" className="hex-fill-dark" />
          </radialGradient>
        </defs>
        <polygon points={HEXAGON} fill={`url(#hex-fill-${tone})`} />
      </svg>
      <span className="hex-content hex-face">{props.children}</span>
      {pie && <HexPie tone={tone} pie={pie} />}
    </button>
  );
}

/** The hover side of a hexagon: the hexagon cut into wedges, named with their share, counted on hover. */
function HexPie({ tone, pie }: { tone: Circle; pie: Pie }) {
  const [over, setOver] = useState<number | null>(null);
  const values = pie.slices.map((s) => s.value);
  const paths = slicePaths(values, WEDGE_REACH);
  const middles = sliceMiddles(values);
  return (
    <span className="hex-pie" aria-hidden="true" onMouseLeave={() => setOver(null)}>
      <svg className="hex-pie-shape" viewBox="0 0 100 87" preserveAspectRatio="none">
        <defs>
          <clipPath id={`hex-clip-${tone}`}>
            <polygon points={HEXAGON} />
          </clipPath>
        </defs>
        {/* clip on the outer group: a clip on the moved group would move with it */}
        <g clipPath={`url(#hex-clip-${tone})`}>
          <g transform={`translate(${MIDDLE.x} ${MIDDLE.y})`}>
            {pie.slices.map((s, i) => (
              <path
                key={s.name}
                d={paths[i]}
                className={`shade-${shadeOf(i, pie.slices.length)} ${s.other ? "is-other" : ""} ${over === i ? "is-over" : ""}`}
                onMouseEnter={() => setOver(i)}
              />
            ))}
          </g>
        </g>
        <polygon className="hex-pie-edge" points={HEXAGON} />
      </svg>
      {pie.slices.map((s, i) => {
        const middle = middles[i];
        if (!middle || (middle.share < LABEL_SHARE && over !== i)) return null;
        const angle = middle.turn * 2 * Math.PI;
        // one slice is the whole hexagon: its name goes in the middle
        const reach = middle.share >= 1 ? 0 : LABEL_REACH;
        const left = (MIDDLE.x + reach * Math.sin(angle)) / 100;
        const top = (MIDDLE.y - reach * Math.cos(angle)) / 87;
        return (
          <span
            key={s.name}
            className={`slice-label ${over === i ? "is-over" : ""}`}
            style={{ left: `${left * 100}%`, top: `${top * 100}%` }}
          >
            <span className="slice-name">{s.name}</span>
            <span className="slice-share">{formatPercent(middle.share)}</span>
            {over === i && <span className="slice-value">{`${s.value.toLocaleString()} ${pie.unit}`}</span>}
          </span>
        );
      })}
    </span>
  );
}

// Arrows from one hexagon to the next: down into Annotations, up into Models; `into` points
// down-right into the Pool from the button above it, and `out` out of Models to the right.
const ARROWS = {
  down: { body: "M6 10 C 46 8, 84 26, 112 60", head: "M99 56 L112 61 L113 47" },
  up: { body: "M6 60 C 46 62, 84 44, 112 10", head: "M99 12 L112 9 L111 23" },
  into: { body: "M6 8 C 50 6, 92 22, 108 58", head: "M96 52 L108 60 L111 45" },
  // out of the hexagon's bottom on the left, round under the button, and back in on the right
  loop: { body: "M34 4 C 4 34, 26 66, 60 66 C 94 66, 116 34, 86 4", head: "M80 15 L86 4 L97 9" },
  // out of the hexagon's bottom and away to the right, over the button below it
  out: { body: "M14 4 C 16 36, 52 58, 110 60", head: "M97 52 L110 60 L98 68" },
};

function Link(props: { lead: Lead; tone: Circle; direction: keyof typeof ARROWS }) {
  const { lead, tone, direction } = props;
  const reason = lead.disabled ?? null;
  const invite = !lead.busy && reason === null ? (lead.invite ?? null) : null;
  const arrow = ARROWS[direction];
  return (
    <div className={`step-link step-link-${direction} step-link-${tone}`}>
      <div className="lead-what">
        <button
          type="button"
          className={`lead-button ${lead.busy ? "is-busy" : ""} ${invite ? "is-inviting" : ""}`}
          onClick={lead.onClick}
          disabled={reason !== null}
          title={reason ?? invite?.title ?? undefined}
        >
          {lead.busy && <span className="pulse" aria-hidden="true" />}
          {lead.busy ?? lead.label}
        </button>
        {invite && <span className="lead-note">{invite.note}</span>}
      </div>
      <svg className="lead-arrow" viewBox="0 0 120 70" aria-hidden="true">
        <path d={arrow.body} />
        <path d={arrow.head} />
      </svg>
    </div>
  );
}

// A hexagon stretched sideways in a 100 × 34 box, and a pair of glasses of two small hexagons on it.
const STRETCHED = "13,2 87,2 98,17 87,32 13,32 2,17";
const LENS = 7;
function lens(cx: number): string {
  const h = LENS * (Math.sqrt(3) / 2);
  const corners: [number, number][] = [
    [cx - LENS, 17], [cx - LENS / 2, 17 - h], [cx + LENS / 2, 17 - h], [cx + LENS, 17], [cx + LENS / 2, 17 + h], [cx - LENS / 2, 17 + h],
  ];
  return corners.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
}

/** Inspect: smaller and quieter than the three hexagons, its name above it. */
function InspectButton({ lead }: { lead: Lead }) {
  const reason = lead.disabled ?? null;
  return (
    <div className="inspect-lead">
      <span className="inspect-name" aria-hidden="true">{lead.busy ?? lead.label}</span>
      <button
        type="button"
        className={`inspect-button ${lead.busy ? "is-busy" : ""}`}
        onClick={lead.onClick}
        disabled={reason !== null}
        title={reason ?? "Go through images with a model's Predictions drawn on"}
        aria-label={lead.busy ?? lead.label}
      >
        <svg viewBox="0 0 100 34" aria-hidden="true">
          <polygon className="inspect-shape" points={STRETCHED} />
          <polygon className="inspect-glasses" points={lens(39)} />
          <polygon className="inspect-glasses" points={lens(61)} />
          <line className="inspect-glasses" x1={39 + LENS} y1={17} x2={61 - LENS} y2={17} />
        </svg>
      </button>
    </div>
  );
}
