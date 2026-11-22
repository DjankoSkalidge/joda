import { useState } from "react";
import type { Epoch } from "../api/client";
import { formatScore } from "../numbers";

const W = 600;
const H = 160;
const PAD = 6;

/** One line, mAP50-95 on val per epoch, with a crosshair and its value on hover. */
export function EpochChart({ epochs, planned }: { epochs: Epoch[]; planned: number | null }) {
  const [hover, setHover] = useState<number | null>(null);
  const points = epochs.filter((e) => e.map50_95 !== null);
  if (points.length < 2) return <p className="muted small">The chart starts after two epochs.</p>;

  const lastEpoch = Math.max(planned ?? 0, ...points.map((p) => p.epoch));
  const firstEpoch = Math.min(...points.map((p) => p.epoch));
  const top = Math.max(0.05, ...points.map((p) => p.map50_95 ?? 0));
  const x = (epoch: number) => PAD + ((epoch - firstEpoch) / Math.max(1, lastEpoch - firstEpoch)) * (W - 2 * PAD);
  const y = (value: number) => H - PAD - (value / top) * (H - 2 * PAD);
  const path = points.map((p, i) => `${i === 0 ? "M" : "L"}${x(p.epoch).toFixed(1)},${y(p.map50_95 ?? 0).toFixed(1)}`).join(" ");
  const best = points.reduce((a, b) => ((b.map50_95 ?? 0) > (a.map50_95 ?? 0) ? b : a));
  const shown = hover === null ? null : points[hover];

  const onMove = (event: React.PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const epoch = firstEpoch + ((event.clientX - box.left) / box.width) * (lastEpoch - firstEpoch);
    let nearest = 0;
    points.forEach((p, i) => {
      if (Math.abs(p.epoch - epoch) < Math.abs((points[nearest]?.epoch ?? 0) - epoch)) nearest = i;
    });
    setHover(nearest);
  };

  return (
    <figure className="epoch-chart">
      <figcaption>
        mAP50-95 on val, per epoch <span className="muted">· best {formatScore(best.map50_95)} at epoch {best.epoch}</span>
      </figcaption>
      <div className="chart-box">
        <span className="axis-y">{formatScore(top)}</span>
        <div className="plot">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            preserveAspectRatio="none"
            onPointerMove={onMove}
            onPointerLeave={() => setHover(null)}
            role="img"
            aria-label={`mAP50-95 over ${points.length} epochs; best ${formatScore(best.map50_95)} at epoch ${best.epoch}`}
          >
            <line className="grid" x1={0} x2={W} y1={H - PAD} y2={H - PAD} />
            <line className="grid" x1={0} x2={W} y1={y(top)} y2={y(top)} />
            <path className="series" d={path} vectorEffect="non-scaling-stroke" />
            {shown && (
              <line className="crosshair" x1={x(shown.epoch)} x2={x(shown.epoch)} y1={0} y2={H} vectorEffect="non-scaling-stroke" />
            )}
          </svg>
          {/* Placed in percentages of the plot itself, so they sit exactly on the stretched SVG. */}
          {shown && (
            <span className="chart-dot" style={{ left: `${(x(shown.epoch) / W) * 100}%`, top: `${(y(shown.map50_95 ?? 0) / H) * 100}%` }} />
          )}
        </div>
        <div className="axis-x">
          {shown ? (
            <span className="chart-tip" style={{ left: `clamp(3.5rem, ${(x(shown.epoch) / W) * 100}%, calc(100% - 3.5rem))` }}>
              epoch {shown.epoch}: {formatScore(shown.map50_95)}
            </span>
          ) : (
            <>
              <span>epoch {firstEpoch}</span>
              <span>{lastEpoch}</span>
            </>
          )}
        </div>
      </div>
    </figure>
  );
}
