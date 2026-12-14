import { api, type SortCounts, type SortState } from "../api/client";
import { useDashboardBackend } from "../session/backend";
import { SortBoxesView, type SortAct } from "../sorting/SortBoxesView";

const REQUESTS = {
  path: "/api/sort-boxes" as const,
  state: () => api.GET("/api/sort-boxes"),
  act: (what: SortAct, position: number) => {
    if (what.kind === "sort") return api.POST("/api/sort-boxes/sort", { body: { position, option: what.option } });
    if (what.kind === "delete") return api.POST("/api/sort-boxes/delete", { body: { position } });
    if (what.kind === "skip") return api.POST("/api/sort-boxes/skip", { body: { position } });
    return api.POST("/api/sort-boxes/back", { body: { position } });
  },
  close: () => api.DELETE("/api/sort-boxes"),
  signedOut: "Open the link that 'joda serve' printed, then Sort Boxes again.",
};

/**
 * Sort Boxes held by joda serve itself, over the whole Dashboard (ADR 0047): the view sort-boxes
 * --remote shows on a phone, with the Dashboard's session. It closes when the page closes it, and
 * when the page is left.
 */
export function SortBoxesOverlay(props: { initial: SortState; onClosed: (counts: SortCounts | null) => void }) {
  const backend = useDashboardBackend(REQUESTS, props.onClosed);
  return (
    <div className="view-overlay" role="dialog" aria-modal="true" aria-label="Sort Boxes">
      <SortBoxesView backend={backend} initial={props.initial} />
    </div>
  );
}
