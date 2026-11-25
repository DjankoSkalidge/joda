import type { PoolSummary, RunSummary } from "../api/client";
import { annotatedShare, formatPercent } from "../numbers";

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
 * one to the other; Add to Pool, which has nothing before it, points into the Pool from above.
 */
export function Stage(props: {
  pool?: PoolSummary;
  runs?: RunSummary[];
  onOpen: (circle: Circle) => void;
  addToPool: Lead;
  annotate: Lead;
  train: Lead;
}) {
  const { pool, runs, onOpen } = props;
  const share = pool ? annotatedShare(pool) : null;
  const latest = (runs ?? []).slice(-4).reverse();

  return (
    <section className="stage" aria-label="The Project's steps">
      <div className="stage-cell cell-pool">
        <Link lead={props.addToPool} tone="pool" direction="into" />
        <Hexagon tone="pool" onOpen={onOpen}>
          <span className="hex-name">Pool</span>
          {pool ? (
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
        <Hexagon tone="annotations" onOpen={onOpen}>
          <span className="hex-name">Annotations</span>
          <span className="hex-stats">
            <span className="huge">{share === null ? "–" : formatPercent(share)}</span>
            <span className="small">annotated for every Label</span>
          </span>
        </Hexagon>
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
      </div>
    </section>
  );
}

// A flat-topped hexagon in a 100 × 87 box (the height of a regular hexagon 100 wide).
const HEXAGON = "25,1.5 75,1.5 98.5,43.5 75,85.5 25,85.5 1.5,43.5";

function Hexagon(props: { tone: Circle; onOpen: (circle: Circle) => void; children: React.ReactNode }) {
  const { tone } = props;
  return (
    <button type="button" className={`hex hex-${tone}`} onClick={() => props.onOpen(tone)}>
      <svg className="hex-shape" viewBox="0 0 100 87" preserveAspectRatio="none" aria-hidden="true">
        <defs>
          <radialGradient id={`hex-fill-${tone}`} cx="38%" cy="30%" r="75%">
            <stop offset="0%" className="hex-fill-light" />
            <stop offset="100%" className="hex-fill-dark" />
          </radialGradient>
        </defs>
        <polygon points={HEXAGON} fill={`url(#hex-fill-${tone})`} />
      </svg>
      <span className="hex-content">{props.children}</span>
    </button>
  );
}

// Arrows from one hexagon to the next: down into Annotations, up into Models; `into` points
// down-right into the Pool from the button above it.
const ARROWS = {
  down: { body: "M6 10 C 46 8, 84 26, 112 60", head: "M99 56 L112 61 L113 47" },
  up: { body: "M6 60 C 46 62, 84 44, 112 10", head: "M99 12 L112 9 L111 23" },
  into: { body: "M6 8 C 50 6, 92 22, 108 58", head: "M96 52 L108 60 L111 45" },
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
