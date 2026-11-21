import type { PoolSummary } from "../api/client";

/** The Label set as a loose cloud: a Label's size follows its number of Boxes. */
export function LabelCloud({ pool }: { pool?: PoolSummary }) {
  if (!pool) return null;
  const counts = new Map(pool.label_counts.map((count) => [count.label, count.boxes]));
  const most = Math.max(1, ...counts.values());
  return (
    <ul className="label-cloud" aria-label="Labels, sized by their number of Boxes">
      {pool.labels.map((label, index) => {
        const boxes = counts.get(label) ?? 0;
        const weight = Math.log1p(boxes) / Math.log1p(most); // 0 … 1
        const lift = ((hash(label) % 7) - 3) * 0.35; // a steady, hand-placed look
        return (
          <li
            key={label}
            style={{
              fontSize: `${0.95 + weight * 1.5}rem`,
              transform: `translateY(${lift}rem)`,
              opacity: 0.55 + weight * 0.45,
              order: index % 2 === 0 ? index : pool.labels.length - index,
            }}
            title={`${label}: ${boxes.toLocaleString()} Boxes`}
          >
            {label}
          </li>
        );
      })}
    </ul>
  );
}

function hash(text: string): number {
  let h = 0;
  for (const char of text) h = (h * 31 + char.charCodeAt(0)) >>> 0;
  return h;
}
