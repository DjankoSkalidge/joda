import { useMemo, useRef } from "react";
import { api, type SplitCounts, type SplitState } from "../api/client";
import { call, dashboardFailureOf } from "../label_split/client";
import { LabelSplitView, type LabelSplitBackend } from "../label_split/LabelSplitView";
import { useCloseOnLeave } from "./overlay";

/**
 * Sort Boxes held by jdas serve itself, over the whole Dashboard (ADR 0047): the view split-label
 * --remote shows on a phone, with the Dashboard's session, as AnnotateOverlay is for annotate. It
 * holds the Pool's lock while open, so it closes when the page closes it, and when the page is
 * left: nothing is left open unattended.
 */
export function LabelSplitOverlay(props: { initial: SplitState; onClosed: (counts: SplitCounts | null) => void }) {
  const { onClosed } = props;
  const closed = useRef(false);
  const backend = useMemo<LabelSplitBackend>(() => ({
    load: () => call(() => api.GET("/api/label-split"), dashboardFailureOf),
    act: (what, position) => call(() => {
      if (what.kind === "sort") return api.POST("/api/label-split/sort", { body: { position, option: what.option } });
      if (what.kind === "delete") return api.POST("/api/label-split/delete", { body: { position } });
      if (what.kind === "skip") return api.POST("/api/label-split/skip", { body: { position } });
      return api.POST("/api/label-split/back", { body: { position } });
    }, dashboardFailureOf),
    imageUrl: (position) => `/api/label-split/images/${position}`,
    finish: async () => {
      closed.current = true;
      try {
        const { data } = await api.DELETE("/api/label-split");
        onClosed(data ?? null);
      } catch {
        onClosed(null);
      }
      return null;
    },
    signedOut: "Open the link that 'jdas serve' printed, then Sort Boxes again.",
    finishName: "Close",
  }), [onClosed]);
  useCloseOnLeave("/api/label-split", closed);

  return (
    <div className="view-overlay" role="dialog" aria-modal="true" aria-label="Sort Boxes">
      <LabelSplitView backend={backend} initial={props.initial} />
    </div>
  );
}
