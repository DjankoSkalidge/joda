import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";
import { api, detailOf, type InspectionResult, type InspectionState, type InspectionView as View } from "../api/client";
import { THRESHOLD_STEP, boxRect, busyText, clampThreshold, statusParts, tagPlace } from "../inspection";

type Answer = { data?: InspectionState; error?: unknown; response: Response };
type Limits = { lowest: number; highest: number };
type Shown = { position: number; image: string; view: View };

const WAIT_SECONDS = 5;
const THRESHOLD_DELAY_MS = 120; // a slider drag sends its last value, not every one
const MIN_ASK_MS = 200;

function pause(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

/**
 * An Inspection held by jdas serve, shown over the whole Dashboard (ADR 0041): the image with its
 * Predictions and Ground Truth, and the inspect window's keys. Anything that is kept, or needs the
 * model, is the server's; Space and B only change what this page draws.
 */
export function InspectionView(props: {
  initial: InspectionState;
  limits: Limits;
  onClosed: (result: InspectionResult | null) => void;
}) {
  const id = props.initial.id;
  const [state, setState] = useState(props.initial);
  const [shown, setShown] = useState<Shown | null>(null);
  const [threshold, setThreshold] = useState(props.initial.threshold);
  const [showGroundTruth, setShowGroundTruth] = useState(false);
  const [hidePredictions, setHidePredictions] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [gone, setGone] = useState<string | null>(null);
  const live = useRef(true);
  const waiting = useRef(false);
  const inFlight = useRef(false);
  const thresholdTimer = useRef(0);
  const thresholdSent = useRef(0); // only the newest threshold's answer is shown
  const busy = state.busy !== null;

  const apply = useCallback((next: InspectionState) => {
    if (!live.current) return;
    setState(next);
    if (next.view) setShown({ position: next.position, image: next.image, view: next.view });
    if (!next.busy) setThreshold(next.threshold);
  }, []);

  const failed = useCallback((response: Response, error: unknown) => {
    if (response.status === 404) setGone(detailOf(response, error));
    else if (response.status === 401) setGone("Not signed in: open the link that 'jdas serve' printed.");
    else setToast(detailOf(response, error));
  }, []);

  /** Show `next`, and while it is busy, ask again until it is not; one loop at a time. */
  const follow = useCallback(async (next: InspectionState) => {
    apply(next);
    if (!next.busy || waiting.current) return;
    waiting.current = true;
    try {
      let current = next;
      while (current.busy && live.current) {
        const asked = Date.now();
        const { data, error, response } = await api.GET("/api/inspections/{id}", {
          params: { path: { id }, query: { wait: WAIT_SECONDS } },
        });
        if (!data) return failed(response, error);
        current = data;
        apply(current);
        // The server holds the answer until the job is done; one that comes back busy at once
        // (a proxy, a server that does not wait) must not make this loop spin.
        if (current.busy && Date.now() - asked < MIN_ASK_MS) await pause(MIN_ASK_MS);
      }
    } catch {
      setToast("jdas serve is not answering");
    } finally {
      waiting.current = false;
    }
  }, [apply, failed, id]);

  useEffect(() => {
    live.current = true;
    void follow(props.initial);
    return () => {
      live.current = false;
      window.clearTimeout(thresholdTimer.current);
    };
  }, [follow, props.initial]);

  /** One change at a time, and none while busy: as the window ignores keys during a scan. */
  const act = useCallback(async (call: () => Promise<Answer>) => {
    if (inFlight.current || waiting.current || gone) return;
    inFlight.current = true;
    setToast(null);
    try {
      const { data, error, response } = await call();
      if (data) void follow(data);
      else failed(response, error);
    } catch {
      setToast("jdas serve is not answering");
    } finally {
      inFlight.current = false;
    }
  }, [follow, failed, gone]);

  const path = { params: { path: { id } } };
  const go = (direction: 1 | -1) =>
    act(() => api.POST(direction > 0 ? "/api/inspections/{id}/next" : "/api/inspections/{id}/previous", path));
  const mark = () => act(() => api.PUT("/api/inspections/{id}/mark", { ...path, body: { position: state.position, marked: !state.is_marked } }));
  const mistakes = () => act(() => api.PUT("/api/inspections/{id}/only-mistakes", { ...path, body: { on: !state.only_mistakes } }));
  const tiles = () => act(() => api.PUT("/api/inspections/{id}/tiles", { ...path, body: { on: !state.tiled } }));

  const sendThreshold = (value: number) => {
    const next = clampThreshold(value, props.limits.lowest, props.limits.highest);
    setThreshold(next);
    window.clearTimeout(thresholdTimer.current);
    thresholdTimer.current = window.setTimeout(async () => {
      const sent = ++thresholdSent.current;
      try {
        const { data, error, response } = await api.PUT("/api/inspections/{id}/threshold", { ...path, body: { value: next } });
        if (sent !== thresholdSent.current) return; // a newer value is on its way
        if (data) apply(data);
        else failed(response, error);
      } catch {
        setToast("jdas serve is not answering");
      }
    }, THRESHOLD_DELAY_MS);
  };

  const close = useCallback(async () => {
    try {
      const { data, response } = await api.DELETE("/api/inspections/{id}", { params: { path: { id } } });
      if (data) return props.onClosed(data);
      if (response.status === 404) return props.onClosed(null); // closed already, or the server restarted
      setToast("The Inspection could not be closed; try again.");
    } catch {
      setToast("jdas serve is not answering");
    }
  }, [id, props]);

  const stopScan = () => {
    void (async () => {
      try {
        const { data, error, response } = await api.POST("/api/inspections/{id}/stop-scan", { params: { path: { id } } });
        if (data) apply(data);
        else failed(response, error);
      } catch {
        setToast("jdas serve is not answering");
      }
    })();
  };

  // The inspect window's keys. A focused field keeps its own; Space hides the Predictions while held.
  const keys = useRef<(event: KeyboardEvent, down: boolean) => void>(() => {});
  keys.current = (event, down) => {
    const target = event.target as HTMLElement | null;
    if (target && ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName)) return;
    if (event.key === " ") {
      event.preventDefault(); // nor scroll, nor press the focused button
      if (!event.repeat) setHidePredictions(down);
      return;
    }
    if (!down || event.ctrlKey || event.metaKey || event.altKey) return;
    const actions: Record<string, () => void> = {
      ArrowRight: () => void go(1),
      ArrowLeft: () => void go(-1),
      "+": () => sendThreshold(threshold + THRESHOLD_STEP),
      "=": () => sendThreshold(threshold + THRESHOLD_STEP),
      "-": () => sendThreshold(threshold - THRESHOLD_STEP),
      b: () => state.has_ground_truth && setShowGroundTruth((on) => !on),
      m: () => void mark(),
      w: () => state.has_ground_truth && void mistakes(),
      t: () => state.can_tile && void tiles(),
      Escape: () => (state.busy?.kind === "scan" ? stopScan() : void close()),
    };
    const run = actions[event.key.length === 1 ? event.key.toLowerCase() : event.key];
    if (run) {
      event.preventDefault();
      run();
    }
  };
  useEffect(() => {
    const down = (event: KeyboardEvent) => keys.current(event, true);
    const up = (event: KeyboardEvent) => keys.current(event, false);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);

  const view = shown && shown.position === state.position && shown.image === state.image ? shown.view : null;
  const parts = statusParts(state, view);
  const doing = busyText(state);
  const problem = view?.error ?? state.problem;

  return (
    <div className="inspection" role="dialog" aria-modal="true" aria-label={`Inspect with ${state.run}`}>
      <header className="inspection-top">
        <div className="inspection-title">
          <strong>Inspect</strong> <span className="muted">{state.run} · {state.folder}</span>
          {state.messages.length > 0 && (
            <details className="inspection-messages">
              <summary>details</summary>
              <ul>{state.messages.map((message) => <li key={message}>{message}</li>)}</ul>
            </details>
          )}
        </div>
        <button type="button" onClick={() => void close()} title="Close the Inspection; its Marked images are listed in the Dashboard">
          Close (Esc)
        </button>
      </header>

      <p className="inspection-status" role="status">
        {doing ? <><span className="pulse" aria-hidden="true" /> {`${state.position} / ${state.total}    ${doing}`}</> : parts.join("    ")}
        {!doing && problem && <span className="is-problem">    {problem}</span>}
        {!doing && view?.notice && <span className="inspection-notice">    {view.notice}</span>}
      </p>

      <Stage
        id={id}
        state={state}
        view={view}
        showGroundTruth={showGroundTruth}
        hidePredictions={hidePredictions}
      />

      {gone && (
        <div className="inspection-gone" role="alert">
          <p>{gone}</p>
          <button type="button" onClick={() => props.onClosed(null)}>Back to the Dashboard</button>
        </div>
      )}
      {toast && <p className="inspection-toast" role="alert">{toast}</p>}

      <footer className="inspection-bar">
        <div className="button-row">
          <button type="button" onClick={() => void go(-1)} disabled={busy}>◀ Previous (←)</button>
          <button type="button" onClick={() => void go(1)} disabled={busy}>Next (→) ▶</button>
        </div>
        <label className="inspection-threshold">
          Threshold (− / +)
          <input
            type="range"
            min={props.limits.lowest}
            max={props.limits.highest}
            step={0.01}
            value={threshold}
            onChange={(event) => sendThreshold(Number(event.target.value))}
            aria-valuetext={threshold.toFixed(2)}
          />
          <span className="inspection-threshold-value" aria-hidden="true">{threshold.toFixed(2)}</span>
        </label>
        <div className="button-row">
          {state.has_ground_truth && (
            <button type="button" aria-pressed={showGroundTruth} onClick={() => setShowGroundTruth((on) => !on)}>
              {showGroundTruth ? "Hide" : "Show"} Ground Truth (B)
            </button>
          )}
          <button type="button" aria-pressed={state.is_marked} onClick={() => void mark()} disabled={busy}>
            {state.is_marked ? "Unmark (M)" : "Mark (M)"}
          </button>
          {state.has_ground_truth && (
            <button type="button" aria-pressed={state.only_mistakes} onClick={() => void mistakes()} disabled={busy}>
              Only Mistakes: {state.only_mistakes ? "on" : "off"} (W)
            </button>
          )}
          {state.can_tile && (
            <button type="button" aria-pressed={state.tiled} onClick={() => void tiles()} disabled={busy}>
              Tiles: {state.tiled ? "on" : "off"} (T)
            </button>
          )}
          {state.busy?.kind === "scan" && <button type="button" onClick={stopScan}>Stop (Esc)</button>}
        </div>
        <p className="hint">
          Hold Space to hide Predictions
          {state.has_ground_truth && " · Ground Truth is dashed, with the Label in italics below · W shows only the Mistakes"}
          {state.can_tile && " · T adds Predictions from tiles at full resolution, tagged ▪"}
          {state.marked > 0 && ` · ${state.marked} marked`}
        </p>
      </footer>
    </div>
  );
}

/**
 * The image as large as fits, with the boxes on it in percentages of the image. CSS does the fitting
 * (container query units, styles.css); the page only needs the image's shape, once it has loaded.
 */
function Stage(props: { id: string; state: InspectionState; view: View | null; showGroundTruth: boolean; hidePredictions: boolean }) {
  const { state, view } = props;
  const [loaded, setLoaded] = useState<{ src: string; ratio: number } | null>(null);
  const colors = new Map(state.labels.map((label) => [label.name, label.color]));
  const src = `/api/inspections/${encodeURIComponent(props.id)}/images/${state.position}`;
  const ratio = loaded?.src === src ? loaded.ratio : null; // boxes wait for the image they belong on

  return (
    <div className="inspection-stage">
      <div className={`inspection-image${ratio ? " is-fitted" : ""}`} style={ratio ? ({ "--ratio": ratio } as CSSProperties) : undefined}>
        <img
          key={src}
          src={src}
          alt={state.image}
          onLoad={(event) => {
            const { naturalWidth: w, naturalHeight: h } = event.currentTarget;
            if (w > 0 && h > 0) setLoaded({ src, ratio: w / h });
          }}
        />
        {ratio && view && props.showGroundTruth && view.ground_truth_boxes.map((box, i) => (
          <BoxMark key={`m${i}`} box={box} color={colors.get(box.label) ?? "#fff"} text={box.label} groundTruth />
        ))}
        {ratio && view && !props.hidePredictions && [...view.predictions].reverse().map((p, i) => ( // the best drawn last, on top
          <BoxMark key={`p${i}`} box={p} color={colors.get(p.label) ?? "#fff"} text={`${p.label} ${p.confidence.toFixed(2)}${p.from_tiles ? " ▪" : ""}`} />
        ))}
        {ratio && view?.in_test_reserve && <span className="inspection-badge">TEST RESERVE</span>}
      </div>
    </div>
  );
}

function BoxMark(props: { box: View["ground_truth_boxes"][number]; color: string; text: string; groundTruth?: boolean }) {
  const { box, color, groundTruth = false } = props;
  return (
    <div className={`inspection-box${groundTruth ? " is-ground-truth" : ""}`} style={{ ...boxRect(box), borderColor: color }}>
      <span className={`inspection-tag is-${tagPlace(box, groundTruth)}`} style={{ background: color }}>{props.text}</span>
    </div>
  );
}
