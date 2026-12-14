// The Dashboard: three circles (Pool → Annotations → Models) with the steps between them, project
// details and log below, and an overlay per circle (dashboard_design/design.md).
import { useCallback, useEffect, useState } from "react";
import { ClosedNote, ResumeBanner, useDashboardTool } from "./dashboardTool";
import { api, problemText, type AnnotateCounts, type AnnotateState, type AttributeCount, type InspectionResult, type InspectionState, type InspectionSummary, type Problem, type SortCounts, type SortState } from "./api/client";
import { AddToPoolDialog } from "./components/AddToPoolDialog";
import { AnnotateDialog } from "./components/AnnotateDialog";
import { CommandStatus } from "./components/CommandStatus";
import { ExportDialog, exportReason } from "./components/ExportDialog";
import { AnnotateOverlay } from "./components/AnnotateOverlay";
import { AnnotationsPanel, Marked } from "./components/AnnotationsPanel";
import { BottomPanels } from "./components/BottomPanels";
import { InspectDialog } from "./components/InspectDialog";
import { InspectionOverlay } from "./components/InspectionOverlay";
import { LabelCloud } from "./components/LabelCloud";
import { ModelsPanel } from "./components/ModelsPanel";
import { Overlay, type Side } from "./components/Overlay";
import { PoolPanel } from "./components/PoolPanel";
import { RemoteStatus } from "./components/Remote";
import { SortBoxesOverlay } from "./components/SortBoxesOverlay";
import { AddAttributeDialog, EditAttributeDialog, SortBoxesDialog } from "./components/AttributeDialogs";
import { CIRCLE_NAMES, Stage, type Circle } from "./components/Stage";
import { UploadStatus, useUploadToPool } from "./components/UploadDrop";
import { Terminology } from "./components/Terminology";
import { TrainDialog } from "./components/TrainDialog";
import {
  type Draft,
  forgetDraft,
  isDraftEvent,
  leftOutByNewestRun,
  loadDraft,
  sameFolders,
  saveDraft,
  stillListed,
  withoutFolders,
} from "./sourceFolders";
import { inspectionIn, inspectionPath } from "./inspection";
import { count, poolBusy } from "./numbers";
import { themeSettings } from "./theme";
import { addToPoolInvitation, annotateInvitation, sortInvitation, trainInvitation, trainLabel } from "./nudges";
import { polled, usePoll } from "./usePoll";
import { isWindowCommand, usePreferWindows, WindowsContext } from "./windows";
import { WindowStatus } from "./components/WindowStatus";

const loadProject = polled(() => api.GET("/api/project"));
const loadRuns = polled(() => api.GET("/api/runs"));
const loadQueue = polled(() => api.GET("/api/queue"));
const loadCommands = polled(() => api.GET("/api/commands"));
const loadLog = polled(() => api.GET("/api/log"));
const loadNudges = polled(() => api.GET("/api/nudge"));
const loadConfig = polled(() => api.GET("/api/config"));
const loadSession = polled(() => api.GET("/api/session"));

const SIDES: Record<Circle, Side> = { pool: "left", annotations: "bottom", models: "right" };

/** The dialogs over the page; only one is open at a time. */
type Dialog = "train" | "add" | "export" | "inspect" | "annotate" | "add-attribute" | "sort" | { edit: { label: string; attribute: string } };

export function App() {
  const project = usePoll(loadProject, 4);
  const runs = usePoll(loadRuns, 4);
  const queue = usePoll(loadQueue, 4);
  const commands = usePoll(loadCommands, 3);
  const projectLog = usePoll(loadLog, 5);
  const nudge = usePoll(loadNudges, 5);
  const config = usePoll(loadConfig, 300);
  const session = usePoll(loadSession, 30);
  const problem = project.problem ?? runs.problem ?? config.problem;
  const projectName = project.data?.name;
  useEffect(() => {
    const title = themeSettings().title ?? "joda Dashboard";
    document.title = projectName ? `${projectName} · ${title}` : title;
  }, [projectName]);

  const [open, setOpen] = useState<Circle | null>(null);
  const [expanded, setExpanded] = useState(false);
  // The one dialog open over the page, if any; editing an Attribute carries which one.
  const [dialog, setDialog] = useState<Dialog | null>(null);
  const [addId, setAddId] = useState<string | null>(null); // the add-to-pool it started
  const [exportId, setExportId] = useState<string | null>(null); // the quantize it started
  const [focusRun, setFocusRun] = useState<{ run: string; at: number } | null>(null); // a run to open in Models
  const [terms, setTerms] = useState(false);
  // "Prefer Tk windows" (ADR 0047), kept in this browser, and the tool window started here.
  const [preferWindows, setPreferWindows] = usePreferWindows();
  const [windowId, setWindowId] = useState<string | null>(null);
  // The Inspection shown over the page, the last one closed here, and those open in joda serve (ADR 0041).
  const [inspection, setInspection] = useState<InspectionState | null>(null);
  const [inspected, setInspected] = useState<InspectionResult | null>(null);
  const [openInspections, setOpenInspections] = useState<InspectionSummary[]>([]);
  // Source folders switched off for the next run, kept in this browser; null follows the newest run's choice (ADR 0028).
  const [draft, setDraft] = useState<Draft | null>(null);

  const { refresh: refreshProject } = project;
  const { refresh: refreshRuns } = runs;
  const { refresh: refreshQueue } = queue;
  const { refresh: refreshCommands } = commands;
  const { refresh: refreshLog } = projectLog;
  const { refresh: refreshNudge } = nudge;
  const refresh = useCallback(() => {
    refreshProject();
    refreshRuns();
    refreshQueue();
    refreshCommands();
    refreshLog();
    refreshNudge();
  }, [refreshProject, refreshRuns, refreshQueue, refreshCommands, refreshLog, refreshNudge]);

  // Load this browser's draft once the Project is known, and follow other tabs that change it.
  const knownPath = project.data?.path ?? null;
  useEffect(() => {
    if (!knownPath) return;
    setDraft(loadDraft(knownPath));
    const follow = (event: StorageEvent) => {
      if (isDraftEvent(event, knownPath)) setDraft(loadDraft(knownPath));
    };
    window.addEventListener("storage", follow);
    return () => window.removeEventListener("storage", follow);
  }, [knownPath]);
  // A newer run from the Pool (from here or the CLI) replaces the draft: its choice is the new start.
  const knownFrom = project.data ? (project.data.pool.source_folders_from ?? null) : undefined;
  useEffect(() => {
    if (knownPath && knownFrom !== undefined && draft && draft.project === knownPath && draft.basedOn !== knownFrom) {
      forgetDraft(knownPath);
      setDraft(null);
    }
  }, [knownPath, knownFrom, draft]);

  const close = useCallback(() => setOpen(null), []);

  const listInspections = useCallback(async () => {
    try {
      const { data } = await api.GET("/api/inspections");
      if (data) setOpenInspections(data);
    } catch {
      // joda serve is not answering; the problem note above says so
    }
  }, []);
  useEffect(() => void listInspections(), [listInspections]);
  const showInspection = useCallback((state: InspectionState) => {
    setOpen(null);
    setTerms(false);
    setInspected(null);
    setInspection(state);
    // In the address, so loading the page again comes back to it (joda serve answers any path with the page).
    window.history.replaceState(null, "", inspectionPath(state.id));
  }, []);
  const inspectionClosed = useCallback((result: InspectionResult | null) => {
    setInspection(null);
    setInspected(result);
    window.history.replaceState(null, "", "/");
    void listInspections();
  }, [listInspections]);
  useEffect(() => {
    const id = inspectionIn(window.location.pathname);
    if (id === null) return;
    void (async () => {
      try {
        const { data } = await api.GET("/api/inspections/{id}", { params: { path: { id } } });
        if (data) return showInspection(data);
      } catch {
        // joda serve is not answering; the problem note above says so
      }
      window.history.replaceState(null, "", "/"); // closed, or joda serve was started again since
    })();
  }, [showInspection]);
  const resume = async (id: string) => {
    const { data } = await api.GET("/api/inspections/{id}", { params: { path: { id } } });
    if (data) showInspection(data);
    else void listInspections(); // closed meanwhile
  };
  const closeOpenInspection = async (id: string) => {
    const { data } = await api.DELETE("/api/inspections/{id}", { params: { path: { id } } });
    setInspected(data ?? null);
    void listInspections();
  };
  const closeTerms = useCallback(() => setTerms(false), []);
  const closeDialog = useCallback(() => setDialog(null), []);
  /** Open a circle's panel: narrow, or pulled out over the whole screen. */
  const openCircle = (circle: Circle, pulledOut = false) => {
    setExpanded(pulledOut);
    setTerms(false);
    setOpen(circle);
  };

  const pool = project.data?.pool;
  const folders = pool?.source_folders ?? [];
  const projectPath = project.data?.path ?? null;
  const basedOn = pool?.source_folders_from ?? null;
  const runChoice = leftOutByNewestRun(folders);
  // A draft counts only while the run it started from is still the newest run from the Pool, finished or not.
  const current = pool && draft && draft.project === projectPath && draft.basedOn === basedOn ? draft : null;
  const off = current ? stillListed(current.off, folders) : runChoice;
  const changed = current !== null && !sameFolders(off, runChoice);
  const switchFolders = (next: string[]) => {
    if (!projectPath) return;
    if (sameFolders(next, runChoice)) {
      forgetDraft(projectPath);
      setDraft(null);
    } else {
      const saved = { project: projectPath, basedOn, off: next };
      saveDraft(saved);
      setDraft(saved);
    }
  };
  const resetFolders = () => switchFolders(runChoice);
  const running = (runs.data ?? []).find((run) => run.state === "running");
  const annotating = (commands.data ?? []).find((c) => c.command === "annotate" && c.exit_code === null);
  const addingNow = (commands.data ?? []).find((c) => c.command === "add-to-pool" && c.exit_code === null);
  const quantizing = (runs.data ?? []).find((run) => run.quantizing);
  const sorting = (commands.data ?? []).find((c) => c.command === "sort-boxes" && c.exit_code === null);
  const annotatingInWindow = annotating !== undefined && isWindowCommand(annotating);
  const sortingInWindow = sorting !== undefined && isWindowCommand(sorting);
  // A tool's window open now, from this page or from before it was loaded again.
  const openWindow = (commands.data ?? []).find((c) => c.exit_code === null && isWindowCommand(c));
  const windowsReason = config.data && !config.data.windows.available
    ? (config.data.windows.reason ?? "windows cannot open here")
    : null;
  const inWindow = preferWindows && config.data?.windows.available === true;
  const windowStarted = (id: string) => {
    setDialog(null);
    setOpen(null);
    setWindowId(id);
    refresh();
  };
  const hasAttributes = (pool?.label_counts ?? []).some((count) => count.attributes.length > 0);
  const editing = typeof dialog === "object" && dialog ? dialog.edit : null;
  const editingAttribute: AttributeCount | null = editing
    ? (pool?.label_counts.find((c) => c.label === editing.label)?.attributes.find((a) => a.name === editing.attribute) ?? null)
    : null;
  const upload = useUploadToPool(pool, refresh);
  const busyPool = poolBusy(pool);

  // Annotate and Sort Boxes (ADR 0047, 0050): started on a device, shown over this page, open in another
  // tab, or closed. Either holds the Pool, so only one of them is open anywhere.
  const heldSince = pool?.open_in?.started ?? null;
  const annotate = useDashboardTool<AnnotateState, AnnotateCounts>("/api/annotate", heldSince, refresh);
  const sort = useDashboardTool<SortState, SortCounts>("/api/sort-boxes", heldSince, refresh);
  const showingTool = Boolean(annotate.view || sort.view);

  const sortStarted = (id: string) => {
    setDialog(null);
    setOpen(null);
    sort.started(id);
  };
  const sortOpened = (state: SortState) => {
    setDialog(null);
    setOpen(null);
    sort.opened(state);
  };
  const annotateStarted = (id: string) => {
    setDialog(null);
    annotate.started(id);
  };
  const annotateOpened = (state: AnnotateState) => {
    setDialog(null);
    annotate.opened(state);
  };

  return (
    <WindowsContext.Provider value={{ inWindow, onWindow: windowStarted }}>
      <div className={`page ${open || dialog || terms ? "is-behind" : ""}`}>
        <header className="top">
          <h1>{project.data ? project.data.name : "joda"}</h1>
          <LabelCloud pool={pool} />
        </header>

        {problem && <ProblemNote problem={problem} />}

        <Stage
          pool={pool}
          runs={runs.data}
          onOpen={openCircle}
          addToPool={{
            label: "Add to Pool",
            onClick: () => setDialog("add"),
            invite: nudge.data?.add_to_pool ? addToPoolInvitation(nudge.data.add_to_pool) : null,
            busy: addingNow ? "Adding pictures…" : null,
            disabled: addingNow ? "Pictures are being added to the Pool" : busyPool,
          }}
          annotate={{
            label: "Annotate",
            onClick: () => setDialog("annotate"),
            busy: annotating ? (annotatingInWindow ? "Annotating in a window…" : "Annotating on a device…") : null,
            disabled: annotating ? (annotatingInWindow ? "annotate is open in a window" : "annotate --remote is running") : busyPool,
            invite: nudge.data?.annotate ? annotateInvitation(nudge.data.annotate) : null,
          }}
          train={{
            label: trainLabel(nudge.data?.train ?? null),
            onClick: () => setDialog("train"),
            invite: nudge.data?.train ? trainInvitation(nudge.data.train) : null,
            busy: running ? `Training ${running.name}…` : null,
            disabled: running ? `${running.name} is training; open Models to follow or stop it` : null,
          }}
          sort={hasAttributes || sorting ? {
            label: "Sort Boxes",
            onClick: () => setDialog("sort"),
            invite: nudge.data?.sort ? sortInvitation(nudge.data.sort) : null,
            busy: sorting ? (sortingInWindow ? "Sorting Boxes in a window…" : "Sorting Boxes on a device…") : null,
            disabled: sorting ? "sort-boxes is running" : busyPool,
          } : null}
          export={{
            label: "Export",
            onClick: () => setDialog("export"),
            busy: quantizing ? `Quantizing ${quantizing.name}…` : null,
            disabled: quantizing ? `${quantizing.name} is being quantized; open Models to follow it` : exportReason(runs.data),
          }}
          inspect={{
            label: "Inspect",
            onClick: () => setDialog("inspect"),
            disabled: (runs.data ?? []).some((run) => run.onnx) ? null : "No Training run is exported to ONNX yet",
          }}
          upload={upload}
        />
        <div className="stage-status">
          <CommandStatus id={addId} running="Adding pictures to the Pool…" done="Added to the Pool." onEnd={refresh} />
          <UploadStatus upload={upload} />
          <CommandStatus id={exportId} running="Quantizing: converting, then scoring the export and the copy…"
            done="Quantized: the Quantized model is in the run's fold-out in Models." onEnd={refresh} />
          {/* sort-boxes started here on a device, or one still running from before the page was loaded again. */}
          <RemoteStatus tool="sort-boxes" id={sort.id ?? (sorting && !sortingInWindow ? sorting.id : null)} onEnd={refresh} />
          {/* A tool open in its window ("Prefer Tk windows"), started here or before the page was loaded again. */}
          <WindowStatus id={windowId ?? openWindow?.id ?? null} onEnd={refresh} onAnnotate={annotateOpened} />
          {sort.elsewhere && !showingTool && (
            <ResumeBanner resume="Resume here" onResume={() => sortOpened(sort.elsewhere!)} onClose={() => void sort.closeElsewhere()}>
              Sort Boxes is open in another tab of the Dashboard ({sort.elsewhere.label}: {sort.elsewhere.attribute}, Box{" "}
              {Math.min(sort.elsewhere.position, sort.elsewhere.total)} of {sort.elsewhere.total}); the Pool is held until it is closed.
            </ResumeBanner>
          )}
          {sort.counts && (
            <ClosedNote onDismiss={sort.dismiss}>
              Sort Boxes closed: sorted {sort.counts.sorted}, deleted {sort.counts.deleted}, skipped {sort.counts.skipped}. Every decision is saved.
            </ClosedNote>
          )}
          {/* annotate --remote started here, or one still running from before the page was loaded again: its QR code. */}
          <RemoteStatus tool="annotate" id={annotate.id ?? (annotating && !annotatingInWindow ? annotating.id : null)} onEnd={refresh} />
          {annotate.elsewhere && !showingTool && (
            <ResumeBanner resume="Resume here" onResume={() => annotateOpened(annotate.elsewhere!)} onClose={() => void annotate.closeElsewhere()}>
              Annotate is open in another tab of the Dashboard (image {Math.min(annotate.elsewhere.position, annotate.elsewhere.total)}{" "}
              of {annotate.elsewhere.total}); the Pool is held until it is closed.
            </ResumeBanner>
          )}
          {annotate.counts && (
            <ClosedNote onDismiss={annotate.dismiss}>
              Annotate closed: annotated {annotate.counts.annotated}, {count(annotate.counts.background, "Background image")}, discarded {annotate.counts.discarded}, skipped {annotate.counts.skipped}.
            </ClosedNote>
          )}
          {!inspection && openInspections.map((open) => (
            <ResumeBanner key={open.id} resume="Resume" onResume={() => void resume(open.id)} onClose={() => void closeOpenInspection(open.id)}>
              An Inspection with {open.run} is open ({open.position} / {open.total}, {open.marked} marked).
            </ResumeBanner>
          ))}
          {inspected && (
            <div className="inspected">
              <p className="status is-done">
                Inspection closed at {inspected.stopped_at} ({inspected.position} of {inspected.total}).
                {inspected.marked.length === 0 && " No images marked."}
                <button type="button" className="ghost" onClick={() => setInspected(null)} aria-label="Dismiss">✕</button>
              </p>
              <Marked marked={inspected.marked} onAnnotate={annotateOpened} />
            </div>
          )}
        </div>

        <BottomPanels
          project={project.data}
          runs={runs.data}
          commands={commands.data}
          events={projectLog.data}
          session={session.data}
          onRenamed={project.refresh}
          preferWindows={preferWindows}
          onPreferWindows={setPreferWindows}
          windowsReason={windowsReason}
        />
      </div>

      {(["pool", "annotations", "models"] as const).map((circle) => (
        <Overlay
          key={circle}
          side={SIDES[circle]}
          open={open === circle}
          expanded={expanded}
          title={CIRCLE_NAMES[circle]}
          onClose={close}
          onExpand={setExpanded}
        >
          {circle === "pool" && (
            <PoolPanel
              pool={pool}
              onStarted={refresh}
              switchedOff={off}
              changed={changed}
              onSwitch={switchFolders}
              onReset={resetFolders}
            />
          )}
          {circle === "annotations" && (
            <AnnotationsPanel pool={pool} expanded={expanded} onAnnotate={annotateOpened}
              onAddAttribute={() => setDialog("add-attribute")}
              onEditAttribute={(label, attribute) => setDialog({ edit: { label, attribute: attribute.name } })} />
          )}
          {circle === "models" && (
            <ModelsPanel runs={runs.data} config={config.data} poolLabels={pool?.labels} queue={queue.data} onQueueChanged={refresh} onTrain={() => setDialog("train")} onStarted={refresh} onInspect={showInspection} focus={focusRun} />
          )}
        </Overlay>
      ))}

      <button
        type="button"
        className="terms-handle"
        onClick={() => {
          setExpanded(false);
          setTerms(true);
        }}
        title="What the training words and scores mean"
      >
        Terminology
      </button>
      <Overlay side="top" open={terms} expanded={expanded} title="Terminology" onClose={closeTerms} onExpand={setExpanded}>
        <Terminology />
      </Overlay>

      {inspection && (
        <InspectionOverlay
          key={inspection.id}
          initial={inspection}
          limits={{
            lowest: config.data?.inspect.min_confidence_lowest ?? 0.05,
            highest: config.data?.inspect.min_confidence_highest ?? 0.95,
          }}
          onClosed={inspectionClosed}
        />
      )}

      {annotate.view && <AnnotateOverlay initial={annotate.view} onClosed={annotate.closed} />}
      {sort.view && <SortBoxesOverlay initial={sort.view} onClosed={sort.closed} />}

      <AddAttributeDialog
        open={dialog === "add-attribute"}
        pool={pool}
        config={config.data}
        onClose={closeDialog}
        onAdded={refresh}
        onOpened={sortOpened}
        onStarted={sortStarted}
      />
      <EditAttributeDialog
        label={editingAttribute ? (editing?.label ?? null) : null}
        attribute={editingAttribute}
        config={config.data}
        onClose={closeDialog}
        onChanged={refresh}
      />
      <SortBoxesDialog
        open={dialog === "sort"}
        pool={pool}
        onClose={closeDialog}
        onOpened={sortOpened}
        onStarted={sortStarted}
      />

      <AddToPoolDialog
        open={dialog === "add"}
        config={config.data}
        pool={pool}
        project={projectPath}
        events={projectLog.data}
        onClose={closeDialog}
        onStarted={(id) => {
          setDialog(null);
          setAddId(id);
          refresh();
        }}
      />

      <ExportDialog
        open={dialog === "export"}
        runs={runs.data ?? []}
        onClose={closeDialog}
        onStarted={(run, id) => {
          setDialog(null);
          setExportId(id);
          refresh();
          openCircle("models");
          setFocusRun({ run, at: Date.now() });
        }}
      />

      <InspectDialog
        open={dialog === "inspect"}
        runs={runs.data ?? []}
        config={config.data}
        onClose={closeDialog}
        onOpened={showInspection}
      />
      <AnnotateDialog
        open={dialog === "annotate"}
        labels={pool?.labels ?? []}
        runs={runs.data ?? []}
        onClose={closeDialog}
        onOpened={annotateOpened}
        onStarted={annotateStarted}
      />

      <TrainDialog
        open={dialog === "train"}
        config={config.data}
        labels={pool?.labels}
        attributes={Object.fromEntries((pool?.label_counts ?? []).map((count) => [count.label, count.attributes.map((a) => ({ name: a.name, choices: a.choices.map((c) => c.choice) }))]))}
        withoutFolders={withoutFolders(folders, off)}
        folderCount={folders.length}
        onShowFolders={() => {
          setDialog(null);
          openCircle("pool");
        }}
        onClose={closeDialog}
        onStarted={() => {
          setDialog(null); // the draft goes once the new run shows up as the newest run from the Pool
          refresh();
          openCircle("models");
        }}
      />
    </WindowsContext.Provider>
  );
}

function ProblemNote({ problem }: { problem: Problem }) {
  return <p className="problem" role="alert">{problemText(problem)}</p>;
}
