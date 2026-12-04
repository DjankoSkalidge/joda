import { useRef, useState } from "react";
import { api, started, type PoolSummary } from "../api/client";
import { poolBusy } from "../numbers";
import { CommandStatus } from "./CommandStatus";

/** Adding one photo or video by dropping it on the Pool hexagon (ADR 0019).

The file is sent to jdas serve, which runs `jdas add-to-pool` on it with --count 1; the
Manifest records it as `upload:<name>`. Only one file at a time: a folder is added with Add to Pool.
*/
export type Upload = ReturnType<typeof useUploadToPool>;

export function useUploadToPool(pool: PoolSummary | undefined, onStarted: () => void) {
  const [hovering, setHovering] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState<string | null>(null); // the name being uploaded
  const [added, setAdded] = useState<{ id: string; name: string } | null>(null);
  const depth = useRef(0); // dragenter/dragleave also fire for every child the drag crosses

  const busy = poolBusy(pool) ?? (sending ? `Uploading ${sending}…` : null);

  const send = async (file: File) => {
    setProblem(null);
    setAdded(null);
    setSending(file.name);
    const result = await started(
      api.POST("/api/upload-to-pool", {
        params: { query: { filename: file.name } },
        body: file as unknown as string, // sent as it is: the file's own bytes
        bodySerializer: (body: unknown) => body as BodyInit,
        headers: { "Content-Type": "application/octet-stream" },
      }),
    );
    setSending(null);
    if (!result.ok) {
      setProblem(result.detail);
      return;
    }
    setAdded({ id: result.data.id, name: file.name });
    onStarted();
  };

  const take = (items: DataTransferItemList | null, files: FileList | null) => {
    if (busy) {
      setProblem(`${busy}; drop it again once that has ended.`);
      return;
    }
    const folder = items && Array.from(items).some((item) => item.webkitGetAsEntry?.()?.isDirectory);
    if (folder) {
      setProblem("A folder cannot be dropped: add it with Add to Pool.");
      return;
    }
    const file = files?.[0];
    if (!files || !file) return;
    if (files.length > 1) {
      setProblem(`Drop one file at a time (${files.length} were dropped); for many, use Add to Pool.`);
      return;
    }
    void send(file);
  };

  const isFileDrag = (event: React.DragEvent) => Array.from(event.dataTransfer.types).includes("Files");

  const dropHandlers = {
    onDragEnter: (event: React.DragEvent) => {
      if (!isFileDrag(event)) return;
      event.preventDefault();
      depth.current += 1;
      setHovering(true);
    },
    onDragOver: (event: React.DragEvent) => {
      if (!isFileDrag(event)) return;
      event.preventDefault(); // without this, the browser opens the file instead
      event.dataTransfer.dropEffect = busy ? "none" : "copy";
    },
    onDragLeave: (event: React.DragEvent) => {
      if (!isFileDrag(event)) return;
      depth.current = Math.max(0, depth.current - 1);
      if (depth.current === 0) setHovering(false);
    },
    onDrop: (event: React.DragEvent) => {
      if (!isFileDrag(event)) return;
      event.preventDefault();
      depth.current = 0;
      setHovering(false);
      take(event.dataTransfer.items, event.dataTransfer.files);
    },
  };

  return { hovering, problem, sending, added, busy, dropHandlers, onStarted, dismiss: () => setProblem(null) };
}

/** The upload's and the command's progress, under the stage; a problem with a drop stays until dismissed. */
export function UploadStatus({ upload }: { upload: Upload }) {
  const { problem, sending, added } = upload;
  return (
    <>
      {sending && <p className="status" role="status">Uploading {sending}…</p>}
      {problem && (
        <p className="status is-problem" role="alert">
          {problem}
          <button type="button" className="ghost" onClick={upload.dismiss} aria-label="Dismiss">✕</button>
        </p>
      )}
      {added && (
        <CommandStatus key={added.id} id={added.id} running={`Adding ${added.name}…`} done={`Added ${added.name}.`} onEnd={upload.onStarted} />
      )}
    </>
  );
}
