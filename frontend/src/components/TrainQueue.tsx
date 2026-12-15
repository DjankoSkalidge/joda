import { api, started, type QueuedRun, type TrainQueue as Queue } from "../api/client";
import { count } from "../numbers";
import { useSubmit } from "../useSubmit";
import { ProblemLine } from "./Modal";

/**
 * The Train queue (ADR 0052): the runs joda serve starts one after the other, while it runs. Shown
 * above the runs while any wait; each can be moved up or down, retried when it was refused, or removed.
 */
export function TrainQueue(props: { queue?: Queue; onChanged: () => void }) {
  const { sending, problem, send } = useSubmit();
  const queue = props.queue;
  if (!queue || queue.entries.length === 0) return null;
  const waiting = queue.entries.filter((entry) => entry.refused === null).length;
  const act = async (call: () => Promise<{ data?: unknown; error?: unknown; response: Response }>) => {
    await send(() => started(call()));
    props.onChanged();
  };
  const move = (index: number, by: number) => {
    const ids = queue.entries.map((entry) => entry.id);
    const [id] = ids.splice(index, 1);
    if (id === undefined) return;
    ids.splice(index + by, 0, id);
    void act(() => api.PUT("/api/queue/order", { body: { ids } }));
  };

  return (
    <section className="train-queue" aria-label="Train queue">
      <div className="train-queue-head">
        <strong>Queue</strong>
        <span className="muted">
          {count(waiting, "run")} waiting
          {queue.paused ? ", paused" : queue.running ? `, after ${queue.running}` : ""}
        </span>
        {queue.paused ? (
          <button type="button" className="primary" disabled={sending || waiting === 0}
            onClick={() => void act(() => api.POST("/api/queue/resume"))}>
            Resume
          </button>
        ) : (
          <button type="button" disabled={sending} onClick={() => void act(() => api.POST("/api/queue/pause"))}>
            Pause
          </button>
        )}
      </div>
      <p className="hint">
        {queue.paused
          ? "No queued run starts until you resume. "
          : "The next run starts when no run is training or being tested. "}
        The queue is lost when joda serve stops. Each run trains on the Pool as it is when it starts.
      </p>
      <ol className="train-queue-list">
        {queue.entries.map((entry, index) => (
          <li key={entry.id} className={entry.refused ? "is-refused" : undefined}>
            <span className="run-name">{entry.name}</span>
            <span className="muted queued-what">{describe(entry)}</span>
            <span className="queued-actions">
              <button type="button" className="ghost" disabled={sending || index === 0} title="Earlier"
                aria-label={`Move ${entry.name} earlier`} onClick={() => move(index, -1)}>↑</button>
              <button type="button" className="ghost" disabled={sending || index === queue.entries.length - 1}
                title="Later" aria-label={`Move ${entry.name} later`} onClick={() => move(index, 1)}>↓</button>
              {entry.refused && (
                <button type="button" disabled={sending}
                  onClick={() => void act(() => api.POST("/api/queue/{id}/retry", { params: { path: { id: entry.id } } }))}>
                  Retry
                </button>
              )}
              <button type="button" className="ghost" disabled={sending} title="Remove from the queue"
                aria-label={`Remove ${entry.name} from the queue`}
                onClick={() => void act(() => api.DELETE("/api/queue/{id}", { params: { path: { id: entry.id } } }))}>
                ✕
              </button>
            </span>
            {entry.refused && <span className="queued-refused is-problem-text">Refused: {entry.refused}</span>}
          </li>
        ))}
      </ol>
      <ProblemLine problem={problem} />
    </section>
  );
}

/** What a queued run trains: its family and model, and its note. */
function describe(entry: QueuedRun): string {
  const { request } = entry;
  const what = request.model ? `${request.family} ${request.model}` : request.family;
  return request.note ? `${what} · ${request.note}` : what;
}
