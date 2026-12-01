import { useMemo } from "react";
import { api, call } from "./client";
import { LabelSplitView, type LabelSplitBackend } from "./LabelSplitView";

/** The split page of `jdas split-label` (ADR 0046): its session, on a phone, a tablet or a tab, one device at a time. */
export function LabelSplitPage() {
  const backend = useMemo<LabelSplitBackend>(() => ({
    load: () => call(() => api.GET("/api/state")),
    act: (what, position) => call(() => {
      if (what.kind === "sort") return api.POST("/api/sort", { body: { position, option: what.option } });
      if (what.kind === "delete") return api.POST("/api/delete", { body: { position } });
      if (what.kind === "skip") return api.POST("/api/skip", { body: { position } });
      return api.POST("/api/back", { body: { position } });
    }),
    imageUrl: (position) => `/api/image/${position}`,
    finish: async () => {
      try {
        const { response } = await api.POST("/api/finish");
        if (response.status === 401) return "signed-out";
        if (response.status === 423) return "moved";
      } catch {
        // The server may stop before it answers.
      }
      return "finished";
    },
    claim: () => call(() => api.POST("/api/claim")),
    signedOut: "Open the link, or scan the QR code, that jdas split-label printed for this session.",
    finishName: "Finish",
  }), []);
  return <LabelSplitView backend={backend} />;
}
