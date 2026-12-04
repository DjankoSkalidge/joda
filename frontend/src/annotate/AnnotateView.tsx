import { useCallback, useEffect, useRef, useState } from "react";
import type { ToolBackend } from "../session/backend";
import { fetchObjectUrl, useImageCache } from "../session/images";
import { Message, SessionScreens, ToastBar, type SessionWords } from "../session/parts";
import { useToolSession, type Toast } from "../session/useToolSession";
import type { AnnotateState as State } from "./client";
import { SWIPES, type Swipe } from "./gestures";
import { ImageStage } from "./ImageStage";
import { labelFor } from "./labels";
import { plainBox, sameBox, type Box } from "./view";
import { count } from "../numbers";
import { readStored, writeStored } from "../storage";
import "./annotate.css";

const HELP_SEEN = "jdas-annotate-help-seen";
const VIEW = "annotate-view";
const WORDS: SessionWords = {
  closed: "Annotate was closed",
  saved: "Every image saved is in the Pool.",
  moved: "Annotating moved to another device",
  movedText: "Unsaved Boxes here are gone.",
};

/** Save & Next with these Boxes, Skip, Discard or Back. */
export type AnnotateAct = { kind: Swipe; boxes: ReturnType<typeof plainBox>[] };

/**
 * Where an AnnotateView's session is held: annotate --remote's own server, for a phone or tablet,
 * or jdas serve, over the Dashboard (ADR 0047).
 */
export type AnnotateBackend = ToolBackend<State, AnnotateAct>;

/**
 * Annotating a queue of images (ADR 0036, ADR 0047). The session lives on the computer that runs
 * jdas; this view edits the current image's Boxes itself and sends them on Save & Next, so drawing
 * never waits for the Wi-Fi.
 */
export function AnnotateView(props: { backend: AnnotateBackend; initial?: State }) {
  const { backend } = props;
  const [boxes, setBoxes] = useState<Box[]>([]);
  const [history, setHistory] = useState<Box[][]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [label, setLabel] = useState<string | null>(null);
  const [help, setHelp] = useState(() => readStored(HELP_SEEN) === null);
  const shown = useRef<string | null>(null);

  // Another image (or one taken over from another device): its Boxes as saved, and the Label it is due for.
  const onState = useCallback((next: State, fresh: boolean) => {
    const key = `${next.position}:${next.image?.name ?? ""}`;
    if (!fresh && shown.current === key) return;
    shown.current = key;
    setBoxes(next.boxes.map(plainBox));
    setHistory([]);
    setSelected(null);
    const checking = next.labels.filter((l) => l.checking).map((l) => l.name);
    setLabel((current) => labelFor(current, checking, next.still_to_check, next.label));
  }, []);
  const session = useToolSession(backend, props.initial, {
    offline: "No answer from jdas: check the Wi-Fi, or whether the session still runs. Your Boxes are kept.",
    onState,
  });
  const { state, busy, toast, setToast } = session;
  const image = useImage(state, backend.imageUrl, setToast);
  useWakeLock(session.screen === "ready");

  const dirty = state !== null && JSON.stringify(boxes) !== JSON.stringify(state.boxes.map(plainBox));
  // The image's Suggestions as the model drew them (ADR 0045): saved with the other Boxes unless deleted.
  const suggestions = (state?.boxes ?? []).filter((b) => b.suggested).map(plainBox);
  const suggested = boxes.map((box) => suggestions.some((s) => sameBox(s, box)));
  const stillSuggested = suggested.filter(Boolean).length;
  const edit = (next: Box[]) => {
    setHistory((h) => [...h, boxes]);
    setBoxes(next);
  };

  // The newest act, for a toast's button and the keys, which outlive the render that made them.
  const act = async (kind: Swipe) => {
    if (!state || busy) return;
    if (state.done && kind !== "previous") return;
    if (kind === "save" && state.image?.error) {
      return setToast({ text: "This image cannot be read, so it cannot be saved: Skip or Discard it." });
    }
    if (kind === "previous") {
      if (!state.can_go_back) return setToast({ text: "This is the session's first image." });
      if (dirty && !window.confirm("This image has unsaved Boxes. Go back anyway and lose them?")) return;
    }
    const name = state.image?.name;
    const done = await session.run(() => backend.act({ kind, boxes: boxes.map(plainBox) }, state.position),
      () => void latestAct.current(kind));
    if (done && kind === "discard" && name) {
      setToast({ text: `Discarded ${name}.`, action: { name: "Back", run: () => void latestAct.current("previous") } });
    }
  };
  const latestAct = useRef(act);
  latestAct.current = act;

  const finish = async () => {
    if (dirty && !window.confirm(`This image has unsaved Boxes. ${backend.finishName} anyway and lose them?`)) return;
    await session.finish();
  };

  const chooseLabel = (name: string) => {
    if (selected !== null && boxes[selected] && boxes[selected].label !== name) {
      // A Box is selected: it gets the Label, and the next Box too.
      // Its values belong to its old Label's Attributes, so they go (ADR 0050).
      edit(boxes.map((b, i) => (i === selected ? { ...b, label: name, values: {} } : b)));
    }
    setLabel(name);
  };
  const remove = (index: number) => {
    edit(boxes.filter((_, i) => i !== index));
    setSelected(null);
  };
  const undo = () => {
    const before = history[history.length - 1];
    if (!before) return;
    setHistory(history.slice(0, -1));
    setBoxes(before);
    setSelected(null);
  };

  const latestKeys = useRef({ act, undo, remove, chooseLabel, selected, state, help });
  latestKeys.current = { act, undo, remove, chooseLabel, selected, state, help };
  useEffect(() => {
    // The annotate window's keys, for a laptop or a tablet's keyboard.
    const key = (e: KeyboardEvent) => {
      const k = latestKeys.current;
      if (!k.state || e.altKey || (e.target as HTMLElement | null)?.closest("input, textarea, select")) return;
      const command = e.ctrlKey || e.metaKey;
      let handled = true;
      if (command && e.key.toLowerCase() === "z") k.undo();
      else if (command) handled = false;
      else if (e.key === "Enter" || e.key === " ") void k.act("save");
      else if (e.key === "s") void k.act("skip");
      else if (e.key === "d") void k.act("discard");
      else if (e.key === "ArrowLeft") void k.act("previous");
      else if ((e.key === "Delete" || e.key === "Backspace") && k.selected !== null) k.remove(k.selected);
      else if (e.key === "Escape") setSelected(null);
      else if (/^[1-9]$/.test(e.key)) {
        const found = k.state.labels.find((l) => l.number === Number(e.key) && l.checking);
        if (found) k.chooseLabel(found.name);
      } else handled = false;
      if (handled) e.preventDefault();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  const other = <SessionScreens view={VIEW} session={session} backend={backend} words={WORDS} />;
  if (session.screen !== "ready") return other;
  if (!state) return null;

  const colors = Object.fromEntries(state.labels.map((l) => [l.name, l.color]));
  const checking = state.labels.filter((l) => l.checking);
  const current = label ?? checking[0]?.name ?? "";

  if (state.done) {
    const s = state.summary;
    return (
      <Message view={VIEW} title="All done" text="Every image of this session has been dealt with.">
        <dl className="summary">
          <dt>Annotated</dt><dd>{s.annotated}</dd>
          <dt>Background images</dt><dd>{s.background}</dd>
          <dt>Discarded</dt><dd>{s.discarded}</dd>
          <dt>Skipped</dt><dd>{s.skipped}</dd>
          {state.suggesting_from && <><dt>Suggestions kept</dt><dd>{s.kept} of {s.suggested}</dd></>}
        </dl>
        <div className="message-actions">
          <button type="button" onClick={() => void act("previous")} disabled={busy || !state.can_go_back}>Back</button>
          <button type="button" className="primary" onClick={finish}>{backend.finishName}</button>
        </div>
        {toast && <ToastBar toast={toast} onClose={() => setToast(null)} />}
      </Message>
    );
  }

  const due = state.still_to_check.filter((name) => checking.some((l) => l.name === name));
  return (
    <div className={`tool-view ${VIEW} is-framed`}>
      <header className="bar top-bar">
        <span className="where">
          <span className="project">{state.project}</span>
          <span className="position">{state.position} / {state.total}</span>
          <span className="name" title={state.image?.name}>{state.image?.name}</span>
          {state.only && <span className="checking">checking {checking.map((l) => l.name).join(", ")}</span>}
          {!state.only && due.length > 0 && <span className="checking">check {due.join(", ")}</span>}
          {state.suggesting_from && (
            <span className="checking" title="Boxes marked ? are the model's: Save & Next keeps them unless deleted">
              suggestions: {state.suggesting_from}
            </span>
          )}
        </span>
        <span className="top-actions">
          <button type="button" className="ghost" onClick={() => setHelp(true)} aria-label="How it works">?</button>
          <button type="button" onClick={finish}>{backend.finishName}</button>
        </span>
      </header>

      <div className="bar label-bar">
        <div className="labels" role="radiogroup" aria-label="Label">
          {checking.map((l) => (
            <button
              key={l.name}
              type="button"
              role="radio"
              aria-checked={l.name === current}
              className={`label-chip ${l.name === current ? "is-current" : ""}`}
              style={{ "--chip": l.color } as React.CSSProperties}
              onClick={() => chooseLabel(l.name)}
            >
              {l.number <= 9 && <span className="chip-number">{l.number}</span>}
              {l.name}
            </button>
          ))}
        </div>
        <span className="tools">
          {selected !== null && Object.keys(boxes[selected]?.values ?? {}).length > 0 && (
            <span className="muted small box-values" title="The selected Box's values; Sort Boxes sets them">
              {Object.entries(boxes[selected]?.values ?? {}).map(([name, choice]) => `${name}: ${choice}`).join(" · ")}
            </span>
          )}
          <button type="button" onClick={undo} disabled={history.length === 0}>Undo</button>
          <button type="button" className="danger" onClick={() => selected !== null && remove(selected)} disabled={selected === null}>
            Delete
          </button>
        </span>
      </div>

      <ImageStage
        src={image.src}
        message={state.image?.error ? `${state.image.error}\n\nSkip it to leave it for later, or Discard it to never use it.` : image.src ? null : "Loading…"}
        boxes={boxes}
        suggested={suggested}
        locked={state.locked}
        colors={colors}
        label={current}
        selected={selected}
        resetKey={`${state.position}:${state.image?.name ?? ""}`}
        swipes={!busy}
        onAdd={(box) => edit([...boxes, box])}
        onChange={(index, box) => edit(boxes.map((b, i) => (i === index ? box : b)))}
        onDelete={remove}
        onSelect={setSelected}
        onSwipe={(swipe) => void act(swipe)}
      />

      <footer className="bar action-bar">
        <ActionButton swipe="previous" onClick={() => void act("previous")} disabled={busy || !state.can_go_back} />
        <ActionButton swipe="skip" onClick={() => void act("skip")} disabled={busy} />
        <ActionButton swipe="discard" onClick={() => void act("discard")} disabled={busy} className="danger" />
        <span className="spacer" />
        <span className="box-count">
          {boxes.length === 0 ? "no Boxes: a Background image" : count(boxes.length, "Box", "Boxes")}
          {stillSuggested > 0 && `, ${stillSuggested} suggested`}
        </span>
        <ActionButton swipe="save" onClick={() => void act("save")} disabled={busy || Boolean(state.image?.error)} className="primary" />
      </footer>

      {toast && <ToastBar toast={toast} onClose={() => setToast(null)} />}
      {help && <Help suggesting={Boolean(state.suggesting_from)} onClose={() => { writeStored(HELP_SEEN, "1"); setHelp(false); }} />}
    </div>
  );
}

function ActionButton(props: { swipe: Swipe; onClick: () => void; disabled: boolean; className?: string }) {
  const { name, arrow } = SWIPES[props.swipe];
  return (
    <button type="button" className={`action ${props.className ?? ""}`} onClick={props.onClick} disabled={props.disabled}
      title={`${name}: or swipe ${arrow} on the image`}>
      <span className="action-name">{name}</span>
      <span className="action-swipe" aria-hidden="true">swipe {arrow}</span>
    </button>
  );
}

function Help(props: { suggesting: boolean; onClose: () => void }) {
  return (
    <div className="help" role="dialog" aria-label="How it works" onClick={props.onClose}>
      <div className="help-card" onClick={(e) => e.stopPropagation()}>
        <h2>How it works</h2>
        <div className="help-columns">
          <section>
            <h3>Touch</h3>
            <ul>
              <li><b>Draw a Box:</b> with the Pencil, or hold a finger still for a moment, then drag</li>
              <li><b>Swipe ←</b> Save &amp; Next · <b>→</b> Back · <b>↑</b> Skip · <b>↓</b> Discard</li>
              <li><b>Tap</b> a Box to select it: drag its middle to move it, a corner to resize it, a Label to change it</li>
              <li><b>Pinch</b> to zoom, two fingers to pan, <b>double tap</b> to zoom in or out</li>
            </ul>
          </section>
          <section>
            <h3>Mouse and keys</h3>
            <ul>
              <li><b>Drag</b> to draw, <b>right-click</b> a Box to delete it</li>
              <li><b>Enter</b> Save &amp; Next · <b>S</b> Skip · <b>D</b> Discard · <b>←</b> Back</li>
              <li><b>1–9</b> Label · <b>Ctrl+Z</b> Undo · <b>Delete</b> the selected Box</li>
              <li><b>Ctrl + scroll</b> or <b>+ / −</b> to zoom, <b>0</b> for the whole image</li>
            </ul>
          </section>
        </div>
        <p className="muted">Nothing is saved until Save &amp; Next. An image saved without Boxes is a Background image.</p>
        {props.suggesting && (
          <p className="muted">
            Boxes marked <b>?</b> are Suggestions, drawn by a model: delete the wrong ones, fix or draw the rest.
            Save &amp; Next keeps every one not deleted.
          </p>
        )}
        <button type="button" className="primary" onClick={props.onClose}>Start</button>
      </div>
    </div>
  );
}

/** The current image as an object URL, fetched with the session's cookie; the next one is fetched ahead. */
function useImage(
  state: State | null, imageUrl: (position: number) => string, setToast: (toast: Toast) => void,
): { src: string | null } {
  const images = useImageCache<number, string>((url) => url);
  const [src, setSrc] = useState<{ position: number; url: string } | null>(null);
  const [attempt, setAttempt] = useState(0);
  const position = state?.position ?? 0;
  const readable = Boolean(state?.image && !state.image.error);
  const total = state?.total ?? 0;

  useEffect(() => {
    if (!readable) return;
    let live = true;
    const get = (p: number) => images.get(p, () => fetchObjectUrl(imageUrl(p)));
    get(position).then(
      (url) => live && setSrc({ position, url }),
      () => live && setToast({ text: "The image did not arrive.", action: { name: "Try again", run: () => setAttempt((a) => a + 1) } }),
    );
    if (position + 1 <= total) get(position + 1).catch(() => undefined);
    images.keep([position - 1, position, position + 1]); // the one before and after only
    return () => {
      live = false;
    };
  }, [position, readable, total, attempt, setToast, imageUrl, images]);

  return { src: readable && src?.position === position ? src.url : null };
}

/** Keeps the screen on while annotating, where the browser allows it (it needs HTTPS on most). */
function useWakeLock(on: boolean) {
  useEffect(() => {
    if (!on || !("wakeLock" in navigator)) return;
    let lock: WakeLockSentinel | null = null;
    const request = () => {
      if (document.visibilityState !== "visible") return;
      navigator.wakeLock.request("screen").then((l) => (lock = l), () => undefined);
    };
    request();
    document.addEventListener("visibilitychange", request);
    return () => {
      document.removeEventListener("visibilitychange", request);
      void lock?.release().catch(() => undefined);
    };
  }, [on]);
}
