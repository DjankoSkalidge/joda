import { useEffect, type ReactNode } from "react";
import type { ToolBackend } from "./backend";
import type { Toast, ToolSession } from "./useToolSession";
import "./session.css";

/** A whole-page message in a tool view: loading, signed out, finished, all done. */
export function Message(props: { view: string; title: string; text?: string; children?: ReactNode }) {
  return (
    <div className={`tool-view ${props.view} message`}>
      <h1>{props.title}</h1>
      {props.text && <p>{props.text}</p>}
      {props.children}
    </div>
  );
}

/** A short note at the bottom, gone after a while, with a button when there is something to do about it. */
export function ToastBar(props: { toast: Toast; onClose: () => void }) {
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

/** What a tool's screens say, apart from the item itself. */
export type SessionWords = {
  /** "Annotate was closed" */
  closed: string;
  /** What is safe whenever the session ends: "Every image saved is in the Pool." */
  saved: string;
  /** "Annotating moved to another device" */
  moved: string;
  /** What was lost or kept when it moved. */
  movedText: string;
};

/** Every screen but the session's own: loading, signed out, closed meanwhile, moved, finished; null when ready. */
export function SessionScreens<State>(props: {
  view: string;
  session: ToolSession<State>;
  backend: ToolBackend<State, never>;
  words: SessionWords;
}) {
  const { view, session, backend, words } = props;
  switch (session.screen) {
    case "loading":
      return <Message view={view} title="Opening the session…" />;
    case "signed-out":
      return <Message view={view} title="This page is not signed in" text={backend.signedOut} />;
    case "gone":
      return (
        <Message view={view} title={words.closed} text={`${session.gone}. ${words.saved}`}>
          <button type="button" className="primary" onClick={() => void session.finish()}>{backend.finishName}</button>
        </Message>
      );
    case "moved":
      return (
        <Message view={view} title={words.moved} text={`The session is open on another device now. ${words.movedText}`}>
          {backend.claim && <button type="button" className="primary" onClick={() => void session.claim()}>Use it here</button>}
        </Message>
      );
    case "finished":
      return <Message view={view} title="Session finished" text={`${words.saved} You can close this tab.`} />;
    case "ready":
      return null;
  }
}
