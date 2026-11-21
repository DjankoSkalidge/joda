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
 * The three circles, Pool → Annotations → Models, each with the button that starts the step
 * leading into it, and an arrow from that button into the circle.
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
      <Step lead={props.addToPool} tone="pool">
        <button type="button" className="circle circle-pool" onClick={() => onOpen("pool")}>
          <span className="circle-name">Pool</span>
          {pool ? (
            <span className="circle-stats">
              <span className="big">{pool.images.total.toLocaleString()}</span>
              <span>images</span>
              <span className="small">
                {pool.images.unannotated.toLocaleString()} to annotate · {pool.images.lost} lost
              </span>
            </span>
          ) : (
            <span className="circle-stats small">…</span>
          )}
        </button>
      </Step>

      <Step lead={props.annotate} tone="annotations">
        <button type="button" className="circle circle-annotations" onClick={() => onOpen("annotations")}>
          <span className="circle-name">Annotations</span>
          <span className="circle-stats">
            <span className="huge">{share === null ? "–" : formatPercent(share)}</span>
            <span className="small">annotated for every Label</span>
          </span>
        </button>
      </Step>

      <Step lead={props.train} tone="models">
        <button type="button" className="circle circle-models" onClick={() => onOpen("models")}>
          <span className="circle-name">Models</span>
          {latest.length === 0 ? (
            <span className="circle-stats small">no Training runs yet</span>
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
        </button>
      </Step>
    </section>
  );
}

function Step(props: { lead: Lead; tone: Circle; children: React.ReactNode }) {
  const { lead, tone, children } = props;
  const reason = lead.disabled ?? null;
  const invite = !lead.busy && reason === null ? (lead.invite ?? null) : null;
  return (
    <div className={`step step-${tone}`}>
      <div className="lead">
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
          <path d="M6 8 C 50 6, 92 22, 108 58" />
          <path d="M96 52 L108 60 L111 45" />
        </svg>
      </div>
      {children}
    </div>
  );
}
