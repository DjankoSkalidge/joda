import { api, type AnnotateCounts, type AnnotateState } from "../api/client";
import { AnnotateView, type AnnotateAct } from "../annotate/AnnotateView";
import { useDashboardBackend } from "../session/backend";

const REQUESTS = {
  path: "/api/annotate" as const,
  state: () => api.GET("/api/annotate"),
  act: ({ kind, boxes }: AnnotateAct, position: number) => {
    if (kind === "save") return api.POST("/api/annotate/save", { body: { position, boxes } });
    if (kind === "skip") return api.POST("/api/annotate/skip", { body: { position } });
    if (kind === "discard") return api.POST("/api/annotate/discard", { body: { position } });
    return api.POST("/api/annotate/previous", { body: { position } });
  },
  close: () => api.DELETE("/api/annotate"),
  signedOut: "Open the link that 'joda serve' printed, then Annotate again.",
};

/**
 * Annotate held by joda serve itself, over the whole Dashboard (ADR 0047): the view annotate
 * --remote shows on a phone, with the Dashboard's session. It closes when the page closes it, and
 * when the page is left; like closing the window, that drops unsaved Boxes.
 */
export function AnnotateOverlay(props: { initial: AnnotateState; onClosed: (counts: AnnotateCounts | null) => void }) {
  const backend = useDashboardBackend(REQUESTS, props.onClosed);
  return (
    <div className="view-overlay" role="dialog" aria-modal="true" aria-label="Annotate">
      <AnnotateView backend={backend} initial={props.initial} />
    </div>
  );
}
