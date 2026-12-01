import { useMemo, useRef } from "react";
import { api, type AnnotateCounts, type AnnotateState } from "../api/client";
import { AnnotateView, type AnnotateBackend } from "../annotate/AnnotateView";
import { call, dashboardFailureOf } from "../annotate/client";
import { useCloseOnLeave } from "./overlay";

/**
 * Annotate held by jdas serve itself, over the whole Dashboard (ADR 0047): the view annotate
 * --remote shows on a phone, with the Dashboard's session, as LabelSplitOverlay is for Sort Boxes. It
 * holds the Pool's lock while open, so it closes when the page closes it, and when the page is
 * left: nothing is left open unattended. Like closing the window, that drops unsaved Boxes.
 */
export function AnnotateOverlay(props: { initial: AnnotateState; onClosed: (counts: AnnotateCounts | null) => void }) {
  const { onClosed } = props;
  const closed = useRef(false);
  const backend = useMemo<AnnotateBackend>(() => ({
    load: () => call(() => api.GET("/api/annotate"), dashboardFailureOf),
    act: (what, position, boxes) => call(() => {
      if (what === "save") return api.POST("/api/annotate/save", { body: { position, boxes } });
      if (what === "skip") return api.POST("/api/annotate/skip", { body: { position } });
      if (what === "discard") return api.POST("/api/annotate/discard", { body: { position } });
      return api.POST("/api/annotate/previous", { body: { position } });
    }, dashboardFailureOf),
    imageUrl: (position) => `/api/annotate/images/${position}`,
    finish: async () => {
      closed.current = true;
      try {
        const { data } = await api.DELETE("/api/annotate");
        onClosed(data ?? null);
      } catch {
        onClosed(null);
      }
      return null;
    },
    signedOut: "Open the link that 'jdas serve' printed, then Annotate again.",
    finishName: "Close",
  }), [onClosed]);
  useCloseOnLeave("/api/annotate", closed);

  return (
    <div className="view-overlay" role="dialog" aria-modal="true" aria-label="Annotate">
      <AnnotateView backend={backend} initial={props.initial} />
    </div>
  );
}
