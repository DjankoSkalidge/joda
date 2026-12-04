import { useCallback, useEffect, useState, type ReactNode } from "react";
import { api } from "./api/client";

/**
 * Annotate or Sort Boxes as the Dashboard holds it (ADR 0047): the command it started on a device,
 * the session shown over the page, one left open in another tab (to resume or close), and the
 * counts of the last one closed. `heldSince` is when the Pool was taken, so a session open
 * elsewhere is looked for again whenever that changes.
 */
export function useDashboardTool<State, Counts>(
  path: "/api/annotate" | "/api/sort-boxes",
  heldSince: string | null,
  refresh: () => void,
) {
  const [id, setId] = useState<string | null>(null); // the --remote command started here
  const [view, setView] = useState<State | null>(null);
  const [elsewhere, setElsewhere] = useState<State | null>(null);
  const [counts, setCounts] = useState<Counts | null>(null);

  const showing = view !== null;
  useEffect(() => {
    setElsewhere(null);
    if (!heldSince || showing) return;
    let live = true;
    void api.GET(path).then(({ data }) => {
      if (live) setElsewhere((data as State | undefined) ?? null);
    }, () => undefined);
    return () => {
      live = false;
    };
  }, [path, heldSince, showing]);

  const started = (commandId: string) => {
    setId(commandId);
    refresh();
  };
  const opened = (state: State) => {
    setCounts(null);
    setElsewhere(null);
    setView(state);
    refresh();
  };
  const closed = useCallback((closedCounts: Counts | null) => {
    setView(null);
    setCounts(closedCounts);
    refresh();
  }, [refresh]);
  const closeElsewhere = async () => {
    const { data } = await api.DELETE(path);
    setElsewhere(null);
    if (data) setCounts(data as Counts);
    refresh();
  };

  return { id, view, elsewhere, counts, started, opened, closed, closeElsewhere, dismiss: () => setCounts(null) };
}

/** A session left open somewhere else, to take over here or close. */
export function ResumeBanner(props: { children: ReactNode; resume: string; onResume: () => void; onClose: () => void }) {
  return (
    <p className="inspection-resume">
      <span>{props.children}</span>
      <button type="button" className="primary" onClick={props.onResume}>{props.resume}</button>
      <button type="button" onClick={props.onClose}>Close it</button>
    </p>
  );
}

/** What a closed session did, until dismissed. */
export function ClosedNote(props: { children: ReactNode; onDismiss: () => void }) {
  return (
    <p className="status is-done" role="status">
      {props.children}
      <button type="button" className="ghost" onClick={props.onDismiss} aria-label="Dismiss">✕</button>
    </p>
  );
}
