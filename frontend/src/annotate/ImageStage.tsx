import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { DOUBLE_TAP_MS, HOLD_MS, SWIPES, TAP_SLOP, swipeOf, swipeProgress, type Swipe } from "./gestures";
import {
  boxAt, boxFromDrag, boxOnScreen, cornerAt, fit, isZoomed, move, panBy, pinch, resize, toImage, zoomAt,
  type Box, type Corner, type Point, type Size, type View,
} from "./view";

/**
 * The image with its Boxes, and what fingers, a pen and a mouse do on it:
 * - a pen or a mouse draws a Box at once; a finger holds still for a moment first;
 * - a finger swipes: left Save & Next, right Back, up Skip, down Discard (not while zoomed in);
 * - a tap selects a Box; a selected Box moves by its middle and resizes by its corners;
 * - two fingers pinch to zoom and pan; a double tap zooms in or back out; Ctrl + scroll zooms with a mouse;
 * - a right-click deletes the Box under it, as in the annotate window.
 */
export function ImageStage(props: {
  src: string | null;
  /** Shown instead of the image: why it cannot be read, or that it is loading. */
  message: string | null;
  boxes: Box[];
  /** Which of `boxes` are Suggestions, as the model drew them (ADR 0045). */
  suggested: boolean[];
  locked: Box[];
  colors: Record<string, string>;
  label: string;
  selected: number | null;
  /** The image changed: back to the whole image. */
  resetKey: string;
  swipes: boolean;
  onAdd: (box: Box) => void;
  onChange: (index: number, box: Box) => void;
  onDelete: (index: number) => void;
  onSelect: (index: number | null) => void;
  onSwipe: (swipe: Swipe) => void;
}) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [stage, setStage] = useState<Size>({ w: 0, h: 0 });
  // The image's size, measured on load; tied to its src, so a cached image that loads at once is never mistaken.
  const [measured, setMeasured] = useState<{ src: string; size: Size } | null>(null);
  const natural = measured && measured.src === props.src ? measured.size : null;
  const [view, setView] = useState<View | null>(null);
  const [band, setBand] = useState<{ a: Point; b: Point } | null>(null);
  const [draft, setDraft] = useState<{ index: number; box: Box } | null>(null);
  const [shift, setShift] = useState<{ dx: number; dy: number } | null>(null);
  const [holding, setHolding] = useState<Point | null>(null);
  // A swipe that went through stays named a moment after the finger lifts: a quick flick shows it for a few frames only.
  const [done, setDone] = useState<{ swipe: Swipe; at: number } | null>(null);
  useEffect(() => {
    if (!done) return;
    const timer = window.setTimeout(() => setDone(null), SWIPE_SHOWN_MS);
    return () => window.clearTimeout(timer);
  }, [done]);
  const pointers = useRef(new Map<number, Point>());
  const gesture = useRef<Gesture>({ mode: "idle" });
  const lastTap = useRef<{ at: number; p: Point } | null>(null);

  // The handlers read what is on screen now, not what it was when they were made.
  const now = { stage, natural, view, props };
  const latest = useRef(now);
  latest.current = now;

  useLayoutEffect(() => {
    const element = stageRef.current;
    if (!element) return;
    const measure = () => setStage({ w: element.clientWidth, h: element.clientHeight });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    setView(natural && stage.w > 0 ? fit(natural, stage) : null);
  }, [natural, stage, props.resetKey]);

  const reset = useCallback(() => {
    const g = gesture.current;
    if (g.mode === "pending") window.clearTimeout(g.timer);
    gesture.current = { mode: "idle" };
    setBand(null);
    setDraft(null);
    setShift(null);
    setHolding(null);
  }, []);
  useEffect(reset, [props.resetKey, reset]);

  // Ctrl + scroll (or a trackpad's pinch) zooms; scrolling pans a zoomed image. Not passive, to keep the page still.
  useEffect(() => {
    const element = stageRef.current;
    if (!element) return;
    const wheel = (e: WheelEvent) => {
      const { natural, view, stage } = latest.current;
      e.preventDefault();
      if (!natural || !view) return;
      const p = local(element, e);
      if (e.ctrlKey || e.metaKey) setView(zoomAt(view, natural, stage, Math.exp(-e.deltaY * 0.01), p));
      else if (isZoomed(view, natural, stage)) setView(panBy(view, natural, stage, -e.deltaX, -e.deltaY));
    };
    // Safari's own pinch would zoom the whole page.
    const gesture = (e: Event) => e.preventDefault();
    element.addEventListener("wheel", wheel, { passive: false });
    element.addEventListener("gesturestart", gesture);
    return () => {
      element.removeEventListener("wheel", wheel);
      element.removeEventListener("gesturestart", gesture);
    };
  }, []);

  // + and - zoom on the middle, 0 shows the whole image.
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const { natural, view, stage } = latest.current;
      if (!natural || !view || e.ctrlKey || e.metaKey || e.altKey) return;
      const middle = { x: stage.w / 2, y: stage.h / 2 };
      if (e.key === "+" || e.key === "=") setView(zoomAt(view, natural, stage, 1.5, middle));
      else if (e.key === "-") setView(zoomAt(view, natural, stage, 1 / 1.5, middle));
      else if (e.key === "0") setView(fit(natural, stage));
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  const tap = (p: Point, touch: boolean) => {
    const { natural, view, stage, props } = latest.current;
    if (!natural || !view) return;
    const previous = lastTap.current;
    const time = performance.now();
    if (touch && previous && time - previous.at < DOUBLE_TAP_MS && distance(previous.p, p) < 40) {
      lastTap.current = null;
      setView(isZoomed(view, natural, stage) ? fit(natural, stage) : zoomAt(view, natural, stage, 2.5, p));
      return;
    }
    lastTap.current = { at: time, p };
    const index = onImage(view, natural, p) ? boxAt(props.boxes, toImage(view, natural, p)) : -1;
    props.onSelect(index >= 0 ? index : null);
  };

  const down = (e: React.PointerEvent<HTMLDivElement>) => {
    const element = stageRef.current;
    const { natural, view, props } = latest.current;
    if (!element || !natural || !view) return;
    const p = local(element, e);
    pointers.current.set(e.pointerId, p);
    element.setPointerCapture(e.pointerId);
    const touch = e.pointerType === "touch";

    if (touch && pointers.current.size === 2) {
      // A second finger: whatever the first one started becomes a pinch.
      reset();
      const [a, b] = [...pointers.current.values()] as [Point, Point];
      gesture.current = { mode: "pinch", a, b, start: view };
      return;
    }
    if (pointers.current.size > 1 || gesture.current.mode !== "idle") return;
    if (e.pointerType === "mouse" && e.button === 2) {
      const index = onImage(view, natural, p) ? boxAt(props.boxes, toImage(view, natural, p)) : -1;
      if (index >= 0) props.onDelete(index);
      return;
    }
    if (e.pointerType === "mouse" && e.button === 1) {
      gesture.current = { mode: "pan", last: p };
      return;
    }
    if (e.pointerType === "mouse" && e.button !== 0) return;

    const chosen = props.selected !== null ? props.boxes[props.selected] : undefined;
    if (props.selected !== null && chosen) {
      const rect = boxOnScreen(view, natural, chosen);
      const corner = cornerAt(rect, p, touch ? 30 : 14);
      if (corner) {
        gesture.current = { mode: "resize", index: props.selected, corner, box: chosen };
        return;
      }
      if (p.x >= rect.x0 && p.x <= rect.x1 && p.y >= rect.y0 && p.y <= rect.y1) {
        gesture.current = { mode: "move", index: props.selected, start: p, box: chosen, moved: false };
        return;
      }
    }
    if (touch) {
      const timer = window.setTimeout(() => {
        const g = gesture.current;
        if (g.mode !== "pending") return;
        gesture.current = { mode: "draw", start: g.start, touch: true };
        setHolding(null);
        setBand({ a: g.start, b: g.start });
      }, HOLD_MS);
      gesture.current = { mode: "pending", start: p, at: performance.now(), timer };
      setHolding(p);
      return;
    }
    gesture.current = { mode: "draw", start: p, touch: false };
    setBand({ a: p, b: p });
  };

  const moveTo = (e: React.PointerEvent<HTMLDivElement>) => {
    const element = stageRef.current;
    const { natural, view, stage, props } = latest.current;
    if (!element || !natural || !view || !pointers.current.has(e.pointerId)) return;
    const p = local(element, e);
    pointers.current.set(e.pointerId, p);
    const g = gesture.current;
    switch (g.mode) {
      case "pinch": {
        if (pointers.current.size < 2) return;
        const [c, d] = [...pointers.current.values()] as [Point, Point];
        setView(pinch(g.start, natural, stage, g.a, g.b, c, d));
        return;
      }
      case "pending": {
        if (distance(p, g.start) <= TAP_SLOP) return;
        window.clearTimeout(g.timer);
        setHolding(null);
        if (isZoomed(view, natural, stage) || !props.swipes) {
          gesture.current = { mode: "pan", last: p };
          setView(panBy(view, natural, stage, p.x - g.start.x, p.y - g.start.y));
        } else {
          gesture.current = { mode: "swipe", start: g.start, at: g.at };
          setShift({ dx: p.x - g.start.x, dy: p.y - g.start.y });
        }
        return;
      }
      case "swipe":
        setShift({ dx: p.x - g.start.x, dy: p.y - g.start.y });
        return;
      case "pan":
        setView(panBy(view, natural, stage, p.x - g.last.x, p.y - g.last.y));
        gesture.current = { mode: "pan", last: p };
        return;
      case "draw":
        setBand({ a: g.start, b: p });
        return;
      case "move": {
        if (!g.moved && distance(p, g.start) <= TAP_SLOP / 2) return;
        g.moved = true;
        const dx = (p.x - g.start.x) / (natural.w * view.s);
        const dy = (p.y - g.start.y) / (natural.h * view.s);
        setDraft({ index: g.index, box: move(g.box, dx, dy) });
        return;
      }
      case "resize":
        setDraft({ index: g.index, box: resize(g.box, g.corner, toImage(view, natural, p)) });
        return;
    }
  };

  const up = (e: React.PointerEvent<HTMLDivElement>) => {
    const element = stageRef.current;
    const { natural, view, stage, props } = latest.current;
    if (!pointers.current.has(e.pointerId)) return;
    pointers.current.delete(e.pointerId);
    if (!element || !natural || !view) return reset();
    const p = local(element, e);
    const g = gesture.current;
    switch (g.mode) {
      case "pinch":
      case "ended":
        gesture.current = pointers.current.size === 0 ? { mode: "idle" } : { mode: "ended" };
        return;
      case "pending":
        window.clearTimeout(g.timer);
        setHolding(null);
        gesture.current = { mode: "idle" };
        tap(p, true);
        return;
      case "swipe": {
        const swipe = swipeOf(p.x - g.start.x, p.y - g.start.y, performance.now() - g.at, stage);
        reset();
        if (swipe) {
          setDone({ swipe, at: performance.now() });
          props.onSwipe(swipe);
        }
        return;
      }
      case "pan":
        gesture.current = { mode: "idle" };
        return;
      case "draw": {
        const box = boxFromDrag(view, natural, props.label, g.start, p);
        reset();
        if (box) props.onAdd(box);
        else if (!g.touch) tap(p, false);
        return;
      }
      case "move":
      case "resize": {
        const changed = draft && draft.index === g.index ? draft.box : null;
        reset();
        if (changed && JSON.stringify(changed) !== JSON.stringify(g.box) && changed.w > 0 && changed.h > 0) {
          props.onChange(g.index, changed);
        }
        return;
      }
    }
  };

  const cancel = (e: React.PointerEvent<HTMLDivElement>) => {
    pointers.current.delete(e.pointerId);
    reset();
  };

  const boxes = props.boxes.map((box, i) => (draft && draft.index === i ? draft.box : box));
  const live = shift ? swipeProgress(shift.dx, shift.dy, stage) : null;
  // The image follows the finger along the swipe's direction only, and less than the finger.
  const along = live?.swipe === "save" || live?.swipe === "previous" ? { x: (shift?.dx ?? 0) * 0.5, y: 0 }
    : live?.swipe ? { x: 0, y: (shift?.dy ?? 0) * 0.5 } : { x: 0, y: 0 };

  return (
    <div
      ref={stageRef}
      className="image-stage"
      onPointerDown={down}
      onPointerMove={moveTo}
      onPointerUp={up}
      onPointerCancel={cancel}
      onContextMenu={(e) => e.preventDefault()}
    >
      {props.src && (
        <img
          key={props.src}
          src={props.src}
          alt=""
          draggable={false}
          onLoad={(e) => {
            const { naturalWidth: w, naturalHeight: h } = e.currentTarget;
            setMeasured({ src: e.currentTarget.getAttribute("src") ?? "", size: { w, h } });
          }}
          style={view && natural ? {
            left: view.x + along.x, top: view.y + along.y, width: natural.w * view.s, height: natural.h * view.s,
            opacity: live?.swipe ? 1 - live.progress * 0.35 : 1,
          } : { visibility: "hidden" }}
        />
      )}
      {props.message && <div className="stage-message">{props.message}</div>}
      {view && natural && (
        <svg className="stage-boxes" width={stage.w} height={stage.h} aria-hidden="true">
          <g transform={`translate(${along.x} ${along.y})`}>
            {props.locked.map((box, i) => (
              <BoxShape key={`locked-${i}`} box={box} view={view} image={natural} color={props.colors[box.label] ?? "#fff"} locked />
            ))}
            {boxes.map((box, i) => (
              <BoxShape key={i} box={box} view={view} image={natural} color={props.colors[box.label] ?? "#fff"} selected={props.selected === i}
                suggested={props.suggested[i] && !(draft && draft.index === i)} />
            ))}
            {band && (
              <rect
                className="band"
                x={Math.min(band.a.x, band.b.x)}
                y={Math.min(band.a.y, band.b.y)}
                width={Math.abs(band.b.x - band.a.x)}
                height={Math.abs(band.b.y - band.a.y)}
                stroke={props.colors[props.label] ?? "#fff"}
              />
            )}
          </g>
        </svg>
      )}
      {holding && <span className="hold-ring" style={{ left: holding.x, top: holding.y, animationDuration: `${HOLD_MS}ms` }} />}
      {done && !live?.swipe && (
        <div key={done.at} className={`swipe-hint swipe-${done.swipe} is-ready is-done`} style={{ animationDuration: `${SWIPE_SHOWN_MS}ms` }}>
          <span className="swipe-arrow">{SWIPES[done.swipe].arrow}</span> {SWIPES[done.swipe].name}
        </div>
      )}
      {live?.swipe && (
        <div className={`swipe-hint swipe-${live.swipe} ${live.progress >= 1 ? "is-ready" : ""}`} style={{ opacity: 0.25 + live.progress * 0.75 }}>
          <span className="swipe-arrow">{SWIPES[live.swipe].arrow}</span> {SWIPES[live.swipe].name}
        </div>
      )}
    </div>
  );
}

/** How long a swipe that went through stays named. */
const SWIPE_SHOWN_MS = 550;

type Gesture =
  | { mode: "idle" }
  | { mode: "pending"; start: Point; at: number; timer: number }
  | { mode: "draw"; start: Point; touch: boolean }
  | { mode: "swipe"; start: Point; at: number }
  | { mode: "pan"; last: Point }
  | { mode: "pinch"; a: Point; b: Point; start: View }
  | { mode: "ended" } // a pinch's fingers, until the last one lifts
  | { mode: "move"; index: number; start: Point; box: Box; moved: boolean }
  | { mode: "resize"; index: number; corner: Corner; box: Box };

function BoxShape(props: {
  box: Box; view: View; image: Size; color: string; locked?: boolean; selected?: boolean; suggested?: boolean;
}) {
  const r = boxOnScreen(props.view, props.image, props.box);
  const text = props.suggested ? `${props.box.label} ?` : props.box.label;
  const tagWidth = text.length * 7.5 + 10;
  const tagY = r.y0 - 18 >= props.view.y ? r.y0 - 18 : r.y0;
  return (
    <g className={`box ${props.locked ? "is-locked" : ""} ${props.selected ? "is-selected" : ""} ${props.suggested ? "is-suggested" : ""}`}>
      <rect x={r.x0} y={r.y0} width={r.x1 - r.x0} height={r.y1 - r.y0} stroke={props.color} />
      {!props.locked && <rect className="tag" x={r.x0} y={tagY} width={tagWidth} height={18} style={{ fill: props.color }} />}
      <text x={r.x0 + 5} y={tagY + 13} fill={props.locked ? props.color : "#000"}>{text}</text>
      {props.selected &&
        [[r.x0, r.y0], [r.x1, r.y0], [r.x0, r.y1], [r.x1, r.y1]].map(([x, y], i) => (
          <circle key={i} className="handle" cx={x} cy={y} r={8} stroke={props.color} />
        ))}
    </g>
  );
}

function local(element: HTMLElement, e: { clientX: number; clientY: number }): Point {
  const rect = element.getBoundingClientRect();
  return { x: e.clientX - rect.left, y: e.clientY - rect.top };
}

function distance(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function onImage(view: View, image: Size, p: Point): boolean {
  return p.x >= view.x && p.x <= view.x + image.w * view.s && p.y >= view.y && p.y <= view.y + image.h * view.s;
}
