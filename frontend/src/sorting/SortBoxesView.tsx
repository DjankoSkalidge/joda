import { useCallback, useEffect, useRef, useState } from "react";
import type { SortBox as BoxModel, SortFailure as Failure, SortResult, SortState as State } from "./client";
import { cropAround, WHOLE, type Region } from "./region";
import "./sorting.css";

type Screen = "loading" | "ready" | "signed-out" | "moved" | "finished" | "gone";
type Toast = { text: string; action?: { name: string; run: () => void } };
export type Act = { kind: "sort"; option: number } | { kind: "delete" } | { kind: "skip" } | { kind: "back" };

/**
 * Where a SortBoxesView's session is held: sort-boxes' own server, for a phone or tablet, or
 * jdas serve, over the Dashboard (ADR 0050). The two answer with the same models.
 */
export type SortBoxesBackend = {
  load: () => Promise<SortResult>;
  act: (what: Act, position: number) => Promise<SortResult>;
  /** The image of the Box at `position`, fetched with the page's cookie. */
  imageUrl: (position: number) => string;
  /** End the session; null when the caller takes over (the Dashboard closes the view). */
  finish: () => Promise<"finished" | "signed-out" | "moved" | null>;
  /** "Use it here": take the session from another device; only sort-boxes' own server has devices. */
  claim?: () => Promise<SortResult>;
  /** What to say when the page is not signed in. */
  signedOut: string;
  /** The Finish button's name: Finish on a device, Close over the Dashboard. */
  finishName: string;
};

/**
 * Sort Boxes (ADR 0050): a Label's Boxes one at a time, shown on the whole image and in a crop
 * around it, to be given one of an Attribute's Choices. Every decision is saved at once.
 */
export function SortBoxesView(props: { backend: SortBoxesBackend; initial?: State }) {
  const { backend } = props;
  const [screen, setScreen] = useState<Screen>(props.initial ? "ready" : "loading");
  const [state, setState] = useState<State | null>(props.initial ?? null);
  const [gone, setGone] = useState("");
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<Toast | null>(null);
  const image = useImage(state, backend.imageUrl, setToast);

  const apply = useCallback((next: State) => {
    setState(next);
    setScreen("ready");
  }, []);

  const fail = useCallback((failure: Failure, retry?: () => void) => {
    switch (failure.kind) {
      case "signed-out":
        return setScreen("signed-out");
      case "moved":
        return setScreen("moved");
      case "gone":
        setGone(failure.detail);
        return setScreen("gone");
      case "stale":
        setToast({ text: "The session had moved on; this is where it is now." });
        void backend.load().then((r) => (r.ok ? apply(r.state) : undefined));
        return;
      case "offline":
        return setToast({
          text: "No answer from jdas: check the network, or whether the session still runs.",
          action: retry ? { name: "Try again", run: retry } : undefined,
        });
      case "refused":
        return setToast({ text: failure.detail });
    }
  }, [apply, backend]);

  const load = useCallback(async () => {
    const result = await backend.load();
    if (result.ok) apply(result.state);
    else fail(result.failure, () => void load());
  }, [apply, fail, backend]);
  const started = useRef(Boolean(props.initial));
  useEffect(() => {
    if (!started.current) void load();
  }, [load]);

  const act = async (what: Act) => {
    if (!state || busy) return;
    if (what.kind === "back" ? !state.can_go_back : state.done) return;
    setBusy(true);
    setToast(null);
    const result = await backend.act(what, state.position);
    setBusy(false);
    if (!result.ok) return fail(result.failure, () => void latest.current.act(what));
    apply(result.state);
    if (what.kind === "delete") {
      setToast({ text: "Deleted the Box.", action: { name: "Back", run: () => void latest.current.act({ kind: "back" }) } });
    }
  };

  const finish = async () => {
    const ended = await backend.finish();
    if (ended) setScreen(ended);
  };

  const claim = async () => {
    if (!backend.claim) return;
    const result = await backend.claim();
    if (result.ok) apply(result.state);
    else fail(result.failure);
  };

  const latest = useRef({ act, state });
  latest.current = { act, state };
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const { act, state } = latest.current;
      if (!state || e.altKey || e.ctrlKey || e.metaKey) return;
      let handled = true;
      if (/^[1-9]$/.test(e.key) && Number(e.key) <= state.options.length) void act({ kind: "sort", option: Number(e.key) });
      else if (e.key === "Backspace" || e.key === "ArrowLeft") void act({ kind: "back" });
      else if (e.key === "s" || e.key === "S") void act({ kind: "skip" });
      else if (e.key === "Delete" || e.key === "d" || e.key === "D") void act({ kind: "delete" });
      else handled = false;
      if (handled) e.preventDefault();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  if (screen === "loading") return <Message title="Opening the session…" />;
  if (screen === "signed-out") return <Message title="This page is not signed in" text={backend.signedOut} />;
  if (screen === "gone") {
    return (
      <Message title="Sort Boxes was closed" text={`${gone}. Every decision is saved in the Pool.`}>
        <button type="button" className="primary" onClick={finish}>{backend.finishName}</button>
      </Message>
    );
  }
  if (screen === "moved") {
    return (
      <Message title="Sorting moved to another device" text="The session is open on another device now. Every decision so far is saved.">
        {backend.claim && <button type="button" className="primary" onClick={claim}>Use it here</button>}
      </Message>
    );
  }
  if (screen === "finished") {
    return <Message title="Session finished" text="Every decision is saved in the Pool. You can close this tab." />;
  }
  if (!state) return null;

  if (state.done) {
    const s = state.summary;
    return (
      <Message
        title={state.boxes_left ? "All done for now" : `Every ${state.label} has its ${state.attribute}`}
        text={state.boxes_left
          ? `${plural(state.boxes_left, `${state.label} Box`, `${state.label} Boxes`)} without ${state.attribute} left, the skipped ones and any drawn since. Sort Boxes again later to set them.`
          : `Every ${state.label} Box has a ${state.attribute} now.`}
      >
        <dl className="summary">
          {state.options.map((o) => (
            <div key={o.choice} className="summary-row"><dt>{o.choice}</dt><dd>{o.sorted}</dd></div>
          ))}
          <div className="summary-row"><dt>Deleted</dt><dd>{s.deleted}</dd></div>
          <div className="summary-row"><dt>Skipped</dt><dd>{s.skipped}</dd></div>
        </dl>
        <div className="message-actions">
          <button type="button" onClick={() => void act({ kind: "back" })} disabled={busy || !state.can_go_back}>Back</button>
          <button type="button" className="primary" onClick={finish}>{backend.finishName}</button>
        </div>
        {toast && <ToastBar toast={toast} onClose={() => setToast(null)} />}
      </Message>
    );
  }

  const box = state.box;
  const columns = state.options.length <= 3 ? state.options.length : Math.ceil(state.options.length / 2);
  return (
    <div className="sort-view sorting">
      <header className="bar top-bar">
        <span className="where">
          <span className="project">{state.project}</span>
          <span className="position">{state.position} / {state.total}</span>
          <span className="sort-what" style={{ "--chip": state.color } as React.CSSProperties}>
            {state.label}: <b>{state.attribute}?</b>
          </span>
          {box && Object.keys(box.values).length > 0 && (
            <span className="muted small values" title="This Box's other values">
              {Object.entries(box.values).map(([name, choice]) => `${name}: ${choice}`).join(" · ")}
            </span>
          )}
          <span className="name" title={state.image ?? undefined}>{state.image}</span>
        </span>
        <span className="top-actions">
          <span className="muted small">{plural(state.boxes_left, "Box", "Boxes")} left</span>
          <button type="button" onClick={finish} title="Every decision is saved already">{backend.finishName}</button>
        </span>
      </header>

      <div className="sort-views">
        {image.error ? (
          <p className="stage-message">{`${image.error}\n\nSkip it to leave it for later, or Delete the Box.`}</p>
        ) : image.picture && box ? (
          <>
            <Picture picture={image.picture} region={WHOLE} box={box} others={state.others} colors={state.colors}
              color={state.color} label="The whole image" />
            <Picture picture={image.picture} region={cropAround(box)} box={box} others={state.others}
              colors={state.colors} color={state.color} label="The Box, up close" />
          </>
        ) : (
          <p className="stage-message">Loading…</p>
        )}
      </div>

      <footer className="sort-choices">
        <div className="options" style={{ "--columns": columns } as React.CSSProperties}>
          {state.options.map((o) => (
            <button
              key={o.choice}
              type="button"
              className="option"
              style={{ "--chip": state.color } as React.CSSProperties}
              onClick={() => void act({ kind: "sort", option: o.number })}
              disabled={busy}
            >
              <span className="option-number">{o.number}</span>
              <span className="option-label">{o.choice}</span>
            </button>
          ))}
        </div>
        <div className="bar sort-actions">
          <button type="button" onClick={() => void act({ kind: "back" })} disabled={busy || !state.can_go_back} title="Undo the last decision (Backspace)">
            Back
          </button>
          <button type="button" onClick={() => void act({ kind: "skip" })} disabled={busy} title="Leave this Box for a later session (S)">
            Skip
          </button>
          <span className="spacer" />
          <span className="muted small keys">keys 1–{state.options.length} · S skip · Delete · Backspace back</span>
          <button type="button" className="danger" onClick={() => void act({ kind: "delete" })} disabled={busy}
            title={`Not a ${state.label} at all: delete the Box (Delete)`}>
            Delete Box
          </button>
        </div>
      </footer>

      {toast && <ToastBar toast={toast} onClose={() => setToast(null)} />}
    </div>
  );
}

type Loaded = { url: string; width: number; height: number };

/** `region` of the image, with the Box to sort outlined in `color` and the image's other Boxes faint. */
function Picture(props: {
  picture: Loaded; region: Region; box: BoxModel; others: BoxModel[]; colors: Record<string, string>; color: string;
  label: string;
}) {
  const { picture, region, box } = props;
  const { width: W, height: H } = picture;
  const rect = (b: BoxModel) => ({ x: (b.cx - b.w / 2) * W, y: (b.cy - b.h / 2) * H, width: b.w * W, height: b.h * H });
  return (
    <figure className="picture">
      <svg viewBox={`${region.x * W} ${region.y * H} ${region.w * W} ${region.h * H}`} preserveAspectRatio="xMidYMid meet"
        role="img" aria-label={props.label}>
        <image href={picture.url} x={0} y={0} width={W} height={H} />
        {props.others.map((b, i) => (
          <rect key={i} {...rect(b)} className="other-box" stroke={props.colors[b.label] ?? "#fff"} vectorEffect="non-scaling-stroke" />
        ))}
        <rect {...rect(box)} className="shade" vectorEffect="non-scaling-stroke" />
        <rect {...rect(box)} className="the-box" stroke={props.color} vectorEffect="non-scaling-stroke" />
      </svg>
      <figcaption className="muted small">{props.label}</figcaption>
    </figure>
  );
}

function plural(count: number, one: string, many: string): string {
  return `${count.toLocaleString()} ${count === 1 ? one : many}`;
}

function ToastBar(props: { toast: Toast; onClose: () => void }) {
  const { toast, onClose } = props;
  useEffect(() => {
    const timer = window.setTimeout(onClose, toast.action ? 8000 : 4000);
    return () => window.clearTimeout(timer);
  }, [toast, onClose]);
  return (
    <div className="toast" role="status">
      <span>{toast.text}</span>
      {toast.action && (
        <button type="button" onClick={() => { onClose(); toast.action?.run(); }}>{toast.action.name}</button>
      )}
    </div>
  );
}

function Message(props: { title: string; text?: string; children?: React.ReactNode }) {
  return (
    <div className="sort-view message">
      <h1>{props.title}</h1>
      {props.text && <p>{props.text}</p>}
      {props.children}
    </div>
  );
}

/**
 * The current Box's image, loaded with its size, fetched with the session's cookie; the next one is
 * fetched ahead. The Boxes of one image come one after another, so it is fetched once for them all.
 */
function useImage(
  state: State | null, imageUrl: (position: number) => string, setToast: (toast: Toast) => void,
): { picture: Loaded | null; error: string | null } {
  const byImage = useRef(new Map<string, Promise<Loaded>>());
  const [shown, setShown] = useState<{ name: string; picture: Loaded } | null>(null);
  const [error, setError] = useState<{ name: string; text: string } | null>(null);
  const [attempt, setAttempt] = useState(0);
  const position = state?.position ?? 0;
  const name = state?.done ? null : (state?.image ?? null);
  const next = state?.done ? null : (state?.next_image ?? null);

  useEffect(() => {
    if (!name) return;
    let live = true;
    const get = (p: number, image: string) => {
      let promise = byImage.current.get(image);
      if (!promise) {
        promise = fetch(imageUrl(p), { credentials: "same-origin" }).then(async (response) => {
          if (!response.ok) {
            const body = await response.json().catch(() => null);
            throw new Error(typeof body?.detail === "string" ? body.detail : `${response.status}`);
          }
          const url = URL.createObjectURL(await response.blob());
          const size = await new Promise<{ width: number; height: number }>((resolve, reject) => {
            const img = new Image();
            img.onload = () => resolve({ width: img.naturalWidth, height: img.naturalHeight });
            img.onerror = () => reject(new Error("the image cannot be shown"));
            img.src = url;
          });
          return { url, ...size };
        });
        promise.catch(() => byImage.current.delete(image));
        byImage.current.set(image, promise);
      }
      return promise;
    };
    get(position, name).then(
      (picture) => {
        if (!live) return;
        setShown({ name, picture });
        setError(null);
      },
      (e: Error) => {
        if (!live) return;
        if (/^\d+$/.test(e.message)) {
          setToast({ text: "The image did not arrive.", action: { name: "Try again", run: () => setAttempt((a) => a + 1) } });
        } else setError({ name, text: e.message });
      },
    );
    // The next Box's image, when it is another one, is fetched ahead; the others are let go.
    if (next && next !== name) get(position + 1, next).catch(() => undefined);
    for (const [image, promise] of byImage.current) {
      if (image !== name && image !== next) {
        void promise.then((p) => URL.revokeObjectURL(p.url), () => undefined);
        byImage.current.delete(image);
      }
    }
    return () => {
      live = false;
    };
  }, [position, name, next, attempt, imageUrl, setToast]);

  return {
    picture: shown && shown.name === name ? shown.picture : null,
    error: error && error.name === name ? error.text : null,
  };
}
