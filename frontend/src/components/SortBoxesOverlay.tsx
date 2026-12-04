import { useMemo, useRef } from "react";
import { api, type SortCounts, type SortState } from "../api/client";
import { call, dashboardFailureOf } from "../sorting/client";
import { SortBoxesView, type SortBoxesBackend } from "../sorting/SortBoxesView";
import { useCloseOnLeave } from "./overlay";

/**
 * Sort Boxes held by jdas serve itself, over the whole Dashboard (ADR 0047): the view sort-boxes
 * --remote shows on a phone, with the Dashboard's session, as AnnotateOverlay is for annotate. It
 * holds the Pool's lock while open, so it closes when the page closes it, and when the page is
 * left: nothing is left open unattended.
 */
export function SortBoxesOverlay(props: { initial: SortState; onClosed: (counts: SortCounts | null) => void }) {
  const { onClosed } = props;
  const closed = useRef(false);
  const backend = useMemo<SortBoxesBackend>(() => ({
    load: () => call(() => api.GET("/api/sort-boxes"), dashboardFailureOf),
    act: (what, position) => call(() => {
      if (what.kind === "sort") return api.POST("/api/sort-boxes/sort", { body: { position, option: what.option } });
      if (what.kind === "delete") return api.POST("/api/sort-boxes/delete", { body: { position } });
      if (what.kind === "skip") return api.POST("/api/sort-boxes/skip", { body: { position } });
      return api.POST("/api/sort-boxes/back", { body: { position } });
    }, dashboardFailureOf),
    imageUrl: (position) => `/api/sort-boxes/images/${position}`,
    finish: async () => {
      closed.current = true;
      try {
        const { data } = await api.DELETE("/api/sort-boxes");
        onClosed(data ?? null);
      } catch {
        onClosed(null);
      }
      return null;
    },
    signedOut: "Open the link that 'jdas serve' printed, then Sort Boxes again.",
    finishName: "Close",
  }), [onClosed]);
  useCloseOnLeave("/api/sort-boxes", closed);

  return (
    <div className="view-overlay" role="dialog" aria-modal="true" aria-label="Sort Boxes">
      <SortBoxesView backend={backend} initial={props.initial} />
    </div>
  );
}
