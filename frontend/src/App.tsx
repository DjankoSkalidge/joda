// The Dashboard: three circles (Pool → Annotations → Models) with the steps between them, project
// details and log below, and an overlay per circle (dashboard_design/design.md).
import { useCallback, useEffect, useState } from "react";
import { api, problemOf, type Command, type Config, type AddToPoolNudge, type AnnotateNudge, type InspectionResult, type InspectionState, type InspectionSummary, type LogEvent, type Nudges, type Problem, type SortCounts, type SortNudge, type SortState, type AttributeCount, type AnnotateCounts, type AnnotateState, type TrainNudge, type ProjectSummary, type RunSummary, type Session } from "./api/client";
import { AddToPoolDialog } from "./components/AddToPoolDialog";
import { AnnotateDialog } from "./components/AnnotateDialog";
import { CommandStatus } from "./components/CommandStatus";
import { ExportDialog, exportReason } from "./components/ExportDialog";
import { AnnotateOverlay } from "./components/AnnotateOverlay";
import { AnnotationsPanel, Marked } from "./components/AnnotationsPanel";
import { BottomPanels } from "./components/BottomPanels";
import { InspectDialog } from "./components/InspectDialog";
import { InspectionView } from "./components/InspectionView";
import { LabelCloud } from "./components/LabelCloud";
import { ModelsPanel } from "./components/ModelsPanel";
import { Overlay, type Side } from "./components/Overlay";
import { PoolPanel } from "./components/PoolPanel";
import { RemoteAnnotate } from "./components/RemoteAnnotate";
import { SortBoxesOverlay } from "./components/SortBoxesOverlay";
import { AddAttributeDialog, EditAttributeDialog, SortBoxesDialog, SortStatus } from "./components/AttributeDialogs";
import { Stage, type Circle } from "./components/Stage";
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
import { usePoll } from "./usePoll";
import { isWindowCommand, usePreferWindows, WindowsContext } from "./windows";
import { WindowStatus } from "./components/WindowStatus";

async function loadProject() {
  const { data, error, response } = await api.GET("/api/project");
  return data ? { data } : { problem: problemOf(response, error) };
}
async function loadRuns() {
  const { data, error, response } = await api.GET("/api/runs");
  return data ? { data } : { problem: problemOf(response, error) };
}
async function loadCommands() {
  const { data, error, response } = await api.GET("/api/commands");
  return data ? { data } : { problem: problemOf(response, error) };
}
async function loadLog() {
  const { data, error, response } = await api.GET("/api/log");
  return data ? { data } : { problem: problemOf(response, error) };
}
async function loadNudges() {
  const { data, error, response } = await api.GET("/api/nudge");
  return data ? { data } : { problem: problemOf(response, error) };
}
async function loadConfig() {
  const { data, error, response } = await api.GET("/api/config");
  return data ? { data } : { problem: problemOf(response, error) };
}
async function loadSession() {
  const { data, error, response } = await api.GET("/api/session");
  return data ? { data } : { problem: problemOf(response, error) };
}

const SIDES: Record<Circle, Side> = { pool: "left", annotations: "bottom", models: "right" };
const TITLES: Record<Circle, string> = { pool: "Pool", annotations: "Annotations", models: "Models" };

export function App() {
  const project = usePoll<ProjectSummary>(loadProject, 4);
  const runs = usePoll<RunSummary[]>(loadRuns, 4);
  const commands = usePoll<Command[]>(loadCommands, 3);
  const projectLog = usePoll<LogEvent[]>(loadLog, 5);
  const nudge = usePoll<Nudges>(loadNudges, 5);
  const config = usePoll<Config>(loadConfig, 300);
  const session = usePoll<Session>(loadSession, 30);
  const problem = project.problem ?? runs.problem ?? config.problem;
  const projectName = project.data?.name;
  useEffect(() => {
    document.title = projectName ? `${projectName} · jdas Dashboard` : "jdas Dashboard";
  }, [projectName]);

  const [open, setOpen] = useState<Circle | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [training, setTraining] = useState(false);
  const [adding, setAdding] = useState(false); // Add to Pool's config popup
  const [addId, setAddId] = useState<string | null>(null); // the add-to-pool it started
  const [exporting, setExporting] = useState(false); // Export's config popup (ADR 0048)
  const [exportId, setExportId] = useState<string | null>(null); // the quantize it started
  const [focusRun, setFocusRun] = useState<{ run: string; at: number } | null>(null); // a run to open in Models
  const [terms, setTerms] = useState(false);
  const [annotatingDialog, setAnnotatingDialog] = useState(false); // Annotate's config popup (ADR 0044)
  // Annotate (ADR 0047): annotate --remote started here, Annotate over this page, one open in another tab,
  // and how the last closed; the same as Sort Boxes below.
  const [annotateId, setAnnotateId] = useState<string | null>(null);
  // "Prefer Tk windows" (ADR 0047), kept in this browser, and the tool window started here.
  const [preferWindows, setPreferWindows] = usePreferWindows();
  const [windowId, setWindowId] = useState<string | null>(null);
  const [annotateView, setAnnotateView] = useState<AnnotateState | null>(null);
  const [annotateElsewhere, setAnnotateElsewhere] = useState<AnnotateState | null>(null);
  const [annotated, setAnnotated] = useState<AnnotateCounts | null>(null);
  // Attributes (ADR 0050): Add Attribute's dialog, the Attribute being edited, Sort Boxes' dialog, the sort-boxes
  // command started here (on a device), Sort Boxes over this page, one open in another tab, and how the last closed.
  const [attributeDialog, setAttributeDialog] = useState(false);
  const [editing, setEditing] = useState<{ label: string; attribute: string } | null>(null);
  const [sortingDialog, setSortingDialog] = useState(false);
  const [inspectingDialog, setInspectingDialog] = useState(false); // Inspect's config popup
  const [sortId, setSortId] = useState<string | null>(null);
  const [sortView, setSortView] = useState<SortState | null>(null);
  const [sortElsewhere, setSortElsewhere] = useState<SortState | null>(null);
  const [sorted, setSorted] = useState<SortCounts | null>(null);
  // The Inspection shown over the page, the last one closed here, and those open in jdas serve (ADR 0041).
  const [inspection, setInspection] = useState<InspectionState | null>(null);
  const [inspected, setInspected] = useState<InspectionResult | null>(null);
  const [openInspections, setOpenInspections] = useState<InspectionSummary[]>([]);
  // Source folders switched off for the next run, kept in this browser; null follows the newest run's choice (ADR 0028).
  const [draft, setDraft] = useState<Draft | null>(null);

  const { refresh: refreshProject } = project;
  const { refresh: refreshRuns } = runs;
  const { refresh: refreshCommands } = commands;
  const { refresh: refreshLog } = projectLog;
  const { refresh: refreshNudge } = nudge;
  const refresh = useCallback(() => {
    refreshProject();
    refreshRuns();
    refreshCommands();
    refreshLog();
    refreshNudge();
  }, [refreshProject, refreshRuns, refreshCommands, refreshLog, refreshNudge]);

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
      // jdas serve is not answering; the problem note above says so
    }
  }, []);
  useEffect(() => void listInspections(), [listInspections]);
  const showInspection = useCallback((state: InspectionState) => {
    setOpen(null);
    setTerms(false);
    setInspected(null);
    setInspection(state);
    // In the address, so loading the page again comes back to it (jdas serve answers any path with the page).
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
        // jdas serve is not answering; the problem note above says so
      }
      window.history.replaceState(null, "", "/"); // closed, or jdas serve was started again since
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
    setAnnotatingDialog(false);
    setAttributeDialog(false);
    setSortingDialog(false);
    setOpen(null);
    setWindowId(id);
    refresh();
  };
  const hasAttributes = (pool?.label_counts ?? []).some((count) => count.attributes.length > 0);
  const editingAttribute: AttributeCount | null = editing
    ? (pool?.label_counts.find((c) => c.label === editing.label)?.attributes.find((a) => a.name === editing.attribute) ?? null)
    : null;
  const upload = useUploadToPool(pool, refresh);
  const poolBusy = pool?.open_in ? `The Pool is open in ${pool.open_in.command ?? "another jdas command"}` : null;

  const sortStarted = (id: string) => {
    setAttributeDialog(false);
    setSortingDialog(false);
    setOpen(null);
    setSortId(id);
    refresh();
  };
  const sortOpened = (state: SortState) => {
    setAttributeDialog(false);
    setSortingDialog(false);
    setOpen(null);
    setSorted(null);
    setSortElsewhere(null);
    setSortView(state);
    refresh();
  };
  const sortClosed = useCallback((counts: SortCounts | null) => {
    setSortView(null);
    setSorted(counts);
    refresh();
  }, [refresh]);
  const closeSortElsewhere = async () => {
    const { data } = await api.DELETE("/api/sort-boxes");
    setSortElsewhere(null);
    if (data) setSorted(data);
    refresh();
  };

  const annotateStarted = (id: string) => {
    setAnnotatingDialog(false);
    setAnnotateId(id);
    refresh();
  };
  const annotateOpened = (state: AnnotateState) => {
    setAnnotatingDialog(false);
    setAnnotated(null);
    setAnnotateElsewhere(null);
    setAnnotateView(state);
    refresh();
  };
  const annotateClosed = useCallback((counts: AnnotateCounts | null) => {
    setAnnotateView(null);
    setAnnotated(counts);
    refresh();
  }, [refresh]);
  const closeAnnotateElsewhere = async () => {
    const { data } = await api.DELETE("/api/annotate");
    setAnnotateElsewhere(null);
    if (data) setAnnotated(data);
    refresh();
  };

  // Annotate or Sort Boxes open in another tab (or left open by a page that could not close it): offered to
  // resume or close. Either holds the Pool, so only while it is held; at most one of them answers.
  const heldSince = pool?.open_in?.started ?? null;
  const showing = Boolean(sortView || annotateView);
  useEffect(() => {
    if (!heldSince || showing) {
      setSortElsewhere(null);
      setAnnotateElsewhere(null);
      return;
    }
    let live = true;
    void api.GET("/api/sort-boxes").then(({ data }) => {
      if (live) setSortElsewhere(data ?? null);
    }, () => undefined);
    void api.GET("/api/annotate").then(({ data }) => {
      if (live) setAnnotateElsewhere(data ?? null);
    }, () => undefined);
    return () => {
      live = false;
    };
  }, [heldSince, showing]);

  return (
    <WindowsContext.Provider value={{ inWindow, onWindow: windowStarted }}>
      <div className={`page ${open || training || adding || exporting || annotatingDialog || attributeDialog || sortingDialog || inspectingDialog || editing || terms ? "is-behind" : ""}`}>
        <header className="top">
          <h1>{project.data ? project.data.name : "jdas"}</h1>
          <LabelCloud pool={pool} />
        </header>

        {problem && <ProblemNote problem={problem} />}

        <Stage
          pool={pool}
          runs={runs.data}
          onOpen={openCircle}
          addToPool={{
            label: "Add to Pool",
            onClick: () => setAdding(true),
            invite: nudge.data?.add_to_pool ? addToPoolInvitation(nudge.data.add_to_pool) : null,
            busy: addingNow ? "Adding pictures…" : null,
            disabled: addingNow ? "Pictures are being added to the Pool" : poolBusy,
          }}
          annotate={{
            label: "Annotate",
            onClick: () => setAnnotatingDialog(true),
            busy: annotating ? (annotatingInWindow ? "Annotating in a window…" : "Annotating on a device…") : null,
            disabled: annotating ? (annotatingInWindow ? "annotate is open in a window" : "annotate --remote is running") : poolBusy,
            invite: nudge.data?.annotate ? annotateInvitation(nudge.data.annotate) : null,
          }}
          train={{
            label: trainLabel(nudge.data?.train ?? null),
            onClick: () => setTraining(true),
            invite: nudge.data?.train ? trainInvitation(nudge.data.train) : null,
            busy: running ? `Training ${running.name}…` : null,
            disabled: running ? `${running.name} is training; open Models to follow or stop it` : null,
          }}
          sort={hasAttributes || sorting ? {
            label: "Sort Boxes",
            onClick: () => setSortingDialog(true),
            invite: nudge.data?.sort ? sortInvitation(nudge.data.sort) : null,
            busy: sorting ? (sortingInWindow ? "Sorting Boxes in a window…" : "Sorting Boxes on a device…") : null,
            disabled: sorting ? "sort-boxes is running" : poolBusy,
          } : null}
          export={{
            label: "Export",
            onClick: () => setExporting(true),
            busy: quantizing ? `Quantizing ${quantizing.name}…` : null,
            disabled: quantizing ? `${quantizing.name} is being quantized; open Models to follow it` : exportReason(runs.data),
          }}
          inspect={{
            label: "Inspect",
            onClick: () => setInspectingDialog(true),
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
          <SortStatus id={sortId ?? (sorting && !sortingInWindow ? sorting.id : null)} onEnd={refresh} />
          {/* A tool open in its window ("Prefer Tk windows"), started here or before the page was loaded again. */}
          <WindowStatus id={windowId ?? openWindow?.id ?? null} onEnd={refresh} onAnnotate={annotateOpened} />
          {sortElsewhere && (
            <p className="inspection-resume">
              <span>
                Sort Boxes is open in another tab of the Dashboard ({sortElsewhere.label}: {sortElsewhere.attribute}, Box{" "}
                {Math.min(sortElsewhere.position, sortElsewhere.total)} of {sortElsewhere.total}); the Pool is held until it is closed.
              </span>
              <button type="button" className="primary" onClick={() => sortOpened(sortElsewhere)}>Resume here</button>
              <button type="button" onClick={() => void closeSortElsewhere()}>Close it</button>
            </p>
          )}
          {sorted && (
            <p className="status is-done" role="status">
              Sort Boxes closed: sorted {sorted.sorted}, deleted {sorted.deleted}, skipped {sorted.skipped}. Every decision is saved.
              <button type="button" className="ghost" onClick={() => setSorted(null)} aria-label="Dismiss">✕</button>
            </p>
          )}
          {/* annotate --remote started here, or one still running from before the page was loaded again: its QR code. */}
          <RemoteAnnotate id={annotateId ?? (annotating && !annotatingInWindow ? annotating.id : null)} onEnd={refresh} />
          {annotateElsewhere && (
            <p className="inspection-resume">
              <span>
                Annotate is open in another tab of the Dashboard (image {Math.min(annotateElsewhere.position, annotateElsewhere.total)}{" "}
                of {annotateElsewhere.total}); the Pool is held until it is closed.
              </span>
              <button type="button" className="primary" onClick={() => annotateOpened(annotateElsewhere)}>Resume here</button>
              <button type="button" onClick={() => void closeAnnotateElsewhere()}>Close it</button>
            </p>
          )}
          {annotated && (
            <p className="status is-done" role="status">
              Annotate closed: annotated {annotated.annotated}, {annotated.background} Background{" "}
              {annotated.background === 1 ? "image" : "images"}, discarded {annotated.discarded}, skipped {annotated.skipped}.
              <button type="button" className="ghost" onClick={() => setAnnotated(null)} aria-label="Dismiss">✕</button>
            </p>
          )}
          {!inspection && openInspections.map((open) => (
            <p key={open.id} className="inspection-resume">
              <span>An Inspection with {open.run} is open ({open.position} / {open.total}, {open.marked} marked).</span>
              <button type="button" className="primary" onClick={() => void resume(open.id)}>Resume</button>
              <button type="button" onClick={() => void closeOpenInspection(open.id)}>Close it</button>
            </p>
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
          title={TITLES[circle]}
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
              onAddAttribute={() => setAttributeDialog(true)}
              onEditAttribute={(label, attribute) => setEditing({ label, attribute: attribute.name })} />
          )}
          {circle === "models" && (
            <ModelsPanel runs={runs.data} config={config.data} poolLabels={pool?.labels} onTrain={() => setTraining(true)} onStarted={refresh} onInspect={showInspection} focus={focusRun} />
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
        <InspectionView
          key={inspection.id}
          initial={inspection}
          limits={{
            lowest: config.data?.inspect.min_confidence_lowest ?? 0.05,
            highest: config.data?.inspect.min_confidence_highest ?? 0.95,
          }}
          onClosed={inspectionClosed}
        />
      )}

      {annotateView && <AnnotateOverlay initial={annotateView} onClosed={annotateClosed} />}
      {sortView && <SortBoxesOverlay initial={sortView} onClosed={sortClosed} />}

      <AddAttributeDialog
        open={attributeDialog}
        pool={pool}
        config={config.data}
        onClose={() => setAttributeDialog(false)}
        onAdded={refresh}
        onOpened={sortOpened}
        onStarted={sortStarted}
      />
      <EditAttributeDialog
        label={editingAttribute ? (editing?.label ?? null) : null}
        attribute={editingAttribute}
        config={config.data}
        onClose={() => setEditing(null)}
        onChanged={refresh}
      />
      <SortBoxesDialog
        open={sortingDialog}
        pool={pool}
        onClose={() => setSortingDialog(false)}
        onOpened={sortOpened}
        onStarted={sortStarted}
      />

      <AddToPoolDialog
        open={adding}
        config={config.data}
        pool={pool}
        project={projectPath}
        events={projectLog.data}
        onClose={() => setAdding(false)}
        onStarted={(id) => {
          setAdding(false);
          setAddId(id);
          refresh();
        }}
      />

      <ExportDialog
        open={exporting}
        runs={runs.data ?? []}
        onClose={() => setExporting(false)}
        onStarted={(run, id) => {
          setExporting(false);
          setExportId(id);
          refresh();
          openCircle("models");
          setFocusRun({ run, at: Date.now() });
        }}
      />

      <InspectDialog
        open={inspectingDialog}
        runs={runs.data ?? []}
        config={config.data}
        onClose={() => setInspectingDialog(false)}
        onOpened={showInspection}
      />
      <AnnotateDialog
        open={annotatingDialog}
        labels={pool?.labels ?? []}
        runs={runs.data ?? []}
        onClose={() => setAnnotatingDialog(false)}
        onOpened={annotateOpened}
        onStarted={annotateStarted}
      />

      <TrainDialog
        open={training}
        config={config.data}
        labels={pool?.labels}
        attributes={Object.fromEntries((pool?.label_counts ?? []).map((count) => [count.label, count.attributes.map((a) => a.name)]))}
        withoutFolders={withoutFolders(folders, off)}
        folderCount={folders.length}
        onShowFolders={() => {
          setTraining(false);
          openCircle("pool");
        }}
        onClose={() => setTraining(false)}
        onStarted={() => {
          setTraining(false); // the draft goes once the new run shows up as the newest run from the Pool
          refresh();
          openCircle("models");
        }}
      />
    </WindowsContext.Provider>
  );
}

function ProblemNote({ problem }: { problem: Problem }) {
  return (
    <p className="problem" role="alert">
      {problem.kind === "signed-out"
        ? "Not signed in: open the link that 'jdas serve' printed (each start of jdas serve prints a new one)."
        : problem.detail}
    </p>
  );
}

/** What the Add to Pool Nudge says under its button, and in its tooltip. */
function addToPoolInvitation(nudge: AddToPoolNudge): { note: string; title: string } {
  return {
    note: nudge.left === 0 ? "Nothing left to annotate" : `Only ${nudge.left.toLocaleString()} ${nudge.left === 1 ? "image" : "images"} left to annotate`,
    title: `Fewer than ${nudge.limit} images are left to annotate: add pictures before you run out.`,
  };
}

/** What the Annotate Nudge says under its button, on two lines, and in its tooltip. */
function annotateInvitation(nudge: AnnotateNudge): { note: string; title: string } {
  const left = nudge.unannotated + nudge.incomplete;
  return {
    note: `${left.toLocaleString()} ${left === 1 ? "image" : "images"} left\n` +
      `${nudge.incomplete.toLocaleString()} incomplete · ${nudge.unannotated.toLocaleString()} unannotated`,
    title: "Annotate shows these images: the Unannotated ones, and the Incomplete ones, " +
      "annotated before a Label was added and not checked for it yet.",
  };
}

/** What the Sort Boxes Nudge says under its button, and in its tooltip (ADR 0050). */
function sortInvitation(nudge: SortNudge): { note: string; title: string } {
  return {
    note: `${nudge.boxes_left.toLocaleString()} ${nudge.boxes_left === 1 ? "value" : "values"} left to set`,
    title: "Boxes with an Attribute of their Label unset: drawn since it was added, or skipped while sorting.",
  };
}

/** The Train button's words: what the Nudge invites to train, if anything. */
function trainLabel(nudge: TrainNudge | null): string {
  if (!nudge) return "Train";
  return { first_model: "Train your first model", new_data: "Train on new data", new_draw: "Train on the new Test reserve" }[nudge.kind];
}

/** What the Nudge says under the Train button, and in its tooltip. */
function trainInvitation(nudge: TrainNudge): { note: string; title: string } {
  if (nudge.kind === "new_draw") {
    return {
      note: `No model on Reserve draw ${nudge.draw} yet`,
      title: `The Test reserve was reshuffled after ${nudge.run} was trained, so no model can be scored on the new ` +
        "one yet: earlier models learned from some of its images (ADR 0035).",
    };
  }
  if (nudge.kind === "first_model") {
    return {
      note: `Every Label is in ${nudge.images_per_label}+ images`,
      title: `Every Label has Boxes in at least ${nudge.images_per_label} images: enough to train a first model ` +
        "and see where it goes wrong. The Nudge says so again at 50, 100 and 150.",
    };
  }
  const saved = nudge.annotated + nudge.background;
  const note = `${saved.toLocaleString()} ${saved === 1 ? "image" : "images"} annotated since ${nudge.run}`;
  const parts = [
    `${nudge.annotated.toLocaleString()} saved with Boxes and ${nudge.background.toLocaleString()} as Background images, ` +
      `in ${nudge.sessions} annotate ${nudge.sessions === 1 ? "session" : "sessions"} since ${nudge.run} began ` +
      "(an image saved again counts again).",
  ];
  if (nudge.test_reserve_changed) {
    parts.push(`The Test reserve has changed too, so the new run's scores are not directly comparable with ${nudge.run}'s.`);
  }
  return { note: nudge.test_reserve_changed ? `${note} · new test images` : note, title: parts.join(" ") };
}
