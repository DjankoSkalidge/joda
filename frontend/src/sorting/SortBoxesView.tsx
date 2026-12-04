import { useEffect, useRef, useState } from "react";
import { count } from "../numbers";
import type { ToolBackend } from "../session/backend";
import { fetchObjectUrl, ImageFailed, useImageCache } from "../session/images";
import { Message, SessionScreens, ToastBar, type SessionWords } from "../session/parts";
import { useToolSession, type Toast } from "../session/useToolSession";
import type { SortBox as BoxModel, SortState as State } from "./client";
import { cropAround, WHOLE, type Region } from "./region";
import "./sorting.css";

export type SortAct = { kind: "sort"; option: number } | { kind: "delete" } | { kind: "skip" } | { kind: "back" };

/**
 * Where a SortBoxesView's session is held: sort-boxes' own server, for a phone or tablet, or
 * jdas serve, over the Dashboard (ADR 0050).
 */
export type SortBoxesBackend = ToolBackend<State, SortAct>;

const VIEW = "sort-view";
const WORDS: SessionWords = {
  closed: "Sort Boxes was closed",
  saved: "Every decision is saved in the Pool.",
  moved: "Sorting moved to another device",
  movedText: "Every decision so far is saved.",
};

/**
 * Sort Boxes (ADR 0050): a Label's Boxes one at a time, shown on the whole image and in a crop
 * around it, to be given one of an Attribute's Choices. Every decision is saved at once.
 */
export function SortBoxesView(props: { backend: SortBoxesBackend; initial?: State }) {
  const { backend } = props;
  const session = useToolSession(backend, props.initial, {
    offline: "No answer from jdas: check the network, or whether the session still runs.",
  });
  const { state, busy, toast, setToast } = session;
  const image = useImage(state, backend.imageUrl, setToast);

  const act = async (what: SortAct) => {
    if (!state || busy) return;
    if (what.kind === "back" ? !state.can_go_back : state.done) return;
    const done = await session.run(() => backend.act(what, state.position), () => void latest.current.act(what));
    if (done && what.kind === "delete") {
      setToast({ text: "Deleted the Box.", action: { name: "Back", run: () => void latest.current.act({ kind: "back" }) } });
    }
  };

  const finish = () => void session.finish();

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

  if (session.screen !== "ready") return <SessionScreens view={VIEW} session={session} backend={backend} words={WORDS} />;
  if (!state) return null;

  if (state.done) {
    const s = state.summary;
    return (
      <Message
        view={VIEW}
        title={state.boxes_left ? "All done for now" : `Every ${state.label} has its ${state.attribute}`}
        text={state.boxes_left
          ? `${count(state.boxes_left, `${state.label} Box`, `${state.label} Boxes`)} without ${state.attribute} left, the skipped ones and any drawn since. Sort Boxes again later to set them.`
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
    <div className={`tool-view ${VIEW} is-framed`}>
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
          <span className="muted small">{count(state.boxes_left, "Box", "Boxes")} left</span>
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


/**
 * The current Box's image, loaded with its size, fetched with the session's cookie; the next one is
 * fetched ahead. The Boxes of one image come one after another, so it is fetched once for them all.
 */
function useImage(
  state: State | null, imageUrl: (position: number) => string, setToast: (toast: Toast) => void,
): { picture: Loaded | null; error: string | null } {
  const images = useImageCache<string, Loaded>((picture) => picture.url);
  const [shown, setShown] = useState<{ name: string; picture: Loaded } | null>(null);
  const [error, setError] = useState<{ name: string; text: string } | null>(null);
  const [attempt, setAttempt] = useState(0);
  const position = state?.position ?? 0;
  const name = state?.done ? null : (state?.image ?? null);
  const next = state?.done ? null : (state?.next_image ?? null);

  useEffect(() => {
    if (!name) return;
    let live = true;
    const get = (p: number, image: string) => images.get(image, () => loadPicture(imageUrl(p)));
    get(position, name).then(
      (picture) => {
        if (!live) return;
        setShown({ name, picture });
        setError(null);
      },
      (e: unknown) => {
        if (!live) return;
        if (e instanceof ImageFailed && e.detail) setError({ name, text: e.detail });
        else setToast({ text: "The image did not arrive.", action: { name: "Try again", run: () => setAttempt((a) => a + 1) } });
      },
    );
    // The next Box's image, when it is another one, is fetched ahead; the others are let go.
    if (next && next !== name) get(position + 1, next).catch(() => undefined);
    images.keep(next ? [name, next] : [name]);
    return () => {
      live = false;
    };
  }, [position, name, next, attempt, imageUrl, setToast, images]);

  return {
    picture: shown && shown.name === name ? shown.picture : null,
    error: error && error.name === name ? error.text : null,
  };
}

/** An image as an object URL with its size, which the pictures' viewBoxes need. */
async function loadPicture(url: string): Promise<Loaded> {
  const objectUrl = await fetchObjectUrl(url);
  try {
    const size = await new Promise<{ width: number; height: number }>((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve({ width: img.naturalWidth, height: img.naturalHeight });
      img.onerror = () => reject(new ImageFailed("the image cannot be shown"));
      img.src = objectUrl;
    });
    return { url: objectUrl, ...size };
  } catch (e) {
    URL.revokeObjectURL(objectUrl);
    throw e;
  }
}
