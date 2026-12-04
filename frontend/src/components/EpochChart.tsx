import { useState } from "react";
import type { Epoch } from "../api/client";
import { epochAt, epochScale, linePath, mapPoints } from "../lineChart";
import { formatScore } from "../numbers";

const W = 600;
const H = 160;
const PAD = 6;

/** One line, mAP50-95 on val per epoch, with a crosshair and its value on hover. */
export function EpochChart({ epochs, planned }: { epochs: Epoch[]; planned: number | null }) {
  const [hover, setHover] = useState<number | null>(null);
  const points = mapPoints(epochs);
  if (points.length < 2) return <p className="muted small">The chart starts after two epochs.</p>;

  const scale = epochScale(points, { width: W, height: H, pad: PAD }, planned);
  const { firstEpoch, lastEpoch, top, x, y } = scale;
  const best = points.reduce((a, b) => (b.value > a.value ? b : a));
  const shown = hover === null ? null : points[hover];

  // The epoch with a value nearest the pointer.
  const onMove = (event: React.PointerEvent<SVGSVGElement>) => {
    const epoch = epochAt(event, scale);
    const distance = (i: number) => Math.abs((points[i]?.epoch ?? Infinity) - epoch);
    setHover(points.reduce((nearest, _, i) => (distance(i) < distance(nearest) ? i : nearest), 0));
  };

  return (
    <figure className="epoch-chart">
      <figcaption>
        mAP50-95 on val, per epoch <span className="muted">· best {formatScore(best.value)} at epoch {best.epoch}</span>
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
            aria-label={`mAP50-95 over ${points.length} epochs; best ${formatScore(best.value)} at epoch ${best.epoch}`}
          >
            <line className="grid" x1={0} x2={W} y1={H - PAD} y2={H - PAD} />
            <line className="grid" x1={0} x2={W} y1={y(top)} y2={y(top)} />
            <path className="series" d={linePath(points, scale)} vectorEffect="non-scaling-stroke" />
            {shown && (
              <line className="crosshair" x1={x(shown.epoch)} x2={x(shown.epoch)} y1={0} y2={H} vectorEffect="non-scaling-stroke" />
            )}
          </svg>
          {/* Placed in percentages of the plot itself, so they sit exactly on the stretched SVG. */}
          {shown && (
            <span className="chart-dot" style={{ left: `${(x(shown.epoch) / W) * 100}%`, top: `${(y(shown.value) / H) * 100}%` }} />
          )}
        </div>
        <div className="axis-x">
          {shown ? (
            <span className="chart-tip" style={{ left: `clamp(3.5rem, ${(x(shown.epoch) / W) * 100}%, calc(100% - 3.5rem))` }}>
              epoch {shown.epoch}: {formatScore(shown.value)}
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
