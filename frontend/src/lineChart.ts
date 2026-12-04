// What the epoch charts share (EpochChart, CompareRuns' CurveChart): the scales, the lines and where the pointer is.

export type EpochPoint = { epoch: number; value: number };

export type EpochScale = {
  firstEpoch: number;
  lastEpoch: number;
  /** The value at the top of the chart. */
  top: number;
  x: (epoch: number) => number;
  y: (value: number) => number;
};

/** Epochs left to right, 0 to the highest value (at least 0.05) bottom to top, in a `width` × `height` viewBox. */
export function epochScale(points: EpochPoint[], size: { width: number; height: number; pad: number }, planned: number | null = null): EpochScale {
  const { width, height, pad } = size;
  const firstEpoch = Math.min(...points.map((p) => p.epoch));
  const lastEpoch = Math.max(firstEpoch + 1, planned ?? 0, ...points.map((p) => p.epoch));
  const top = Math.max(0.05, ...points.map((p) => p.value));
  return {
    firstEpoch,
    lastEpoch,
    top,
    x: (epoch) => pad + ((epoch - firstEpoch) / (lastEpoch - firstEpoch)) * (width - 2 * pad),
    y: (value) => height - pad - (value / top) * (height - 2 * pad),
  };
}

/** A line through the points in epoch order; a missing epoch (a diverged row) breaks it instead of bridging it. */
export function linePath(points: EpochPoint[], scale: Pick<EpochScale, "x" | "y">): string {
  let d = "";
  let previous: number | null = null;
  for (const p of points) {
    const move = previous !== null && p.epoch === previous + 1 ? "L" : "M";
    d += `${d ? " " : ""}${move}${scale.x(p.epoch).toFixed(1)},${scale.y(p.value).toFixed(1)}`;
    previous = p.epoch;
  }
  return d;
}

/** The epoch under the pointer, as a fraction of the way across the plot, rounded and kept on the chart. */
export function epochAt(event: { clientX: number; currentTarget: Element }, scale: Pick<EpochScale, "firstEpoch" | "lastEpoch">): number {
  const box = event.currentTarget.getBoundingClientRect();
  const { firstEpoch, lastEpoch } = scale;
  const epoch = firstEpoch + ((event.clientX - box.left) / box.width) * (lastEpoch - firstEpoch);
  return Math.min(lastEpoch, Math.max(firstEpoch, Math.round(epoch)));
}

/** The val mAP50-95 of every epoch that has one. */
export function mapPoints(epochs: { epoch: number; map50_95: number | null }[]): EpochPoint[] {
  return epochs.flatMap((e) => (e.map50_95 === null ? [] : [{ epoch: e.epoch, value: e.map50_95 }]));
}
