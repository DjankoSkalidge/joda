// Flat-topped hexagons, as the Dashboard draws them: the three on the stage, Inspect's glasses and
// the Project log's bricks.

/**
 * The corners of a flat-topped hexagon around (x, y), as an SVG `points` list: `halfWidth` to its side
 * corners, `halfHeight` to its top and bottom edges, which start `inset` in from the side corners
 * (half of halfWidth for a regular hexagon; less for one stretched sideways).
 */
export function hexagonPoints(x: number, y: number, halfWidth: number, halfHeight: number, inset = halfWidth / 2): string {
  const corners: [number, number][] = [
    [x - halfWidth, y], [x - halfWidth + inset, y - halfHeight], [x + halfWidth - inset, y - halfHeight],
    [x + halfWidth, y], [x + halfWidth - inset, y + halfHeight], [x - halfWidth + inset, y + halfHeight],
  ];
  return corners.map(([cx, cy]) => `${round(cx)},${round(cy)}`).join(" ");
}

function round(value: number): string {
  return String(Math.round(value * 100) / 100);
}
