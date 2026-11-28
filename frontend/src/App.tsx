// The Dashboard: three circles (Pool → Annotations → Models) with the steps between them, project
// details and log below, and an overlay per circle (dashboard_design/design.md).
import { useCallback, useEffect, useState } from "react";
import { api, problemOf, started, type Command, type Config, type AddToPoolNudge, type AnnotateNudge, type InspectionResult, type InspectionState, type InspectionSummary, type LogEvent, type Nudges, type Problem, type TrainNudge, type ProjectSummary, type RunSummary, type Session } from "./api/client";
import { AnnotateLabels, annotateChoice, annotateDetail, type AnnotateOn } from "./components/AnnotateLabels";
import { AnnotationsPanel, Marked } from "./components/AnnotationsPanel";
import { BottomPanels } from "./components/BottomPanels";
import { CommandStatus } from "./components/CommandStatus";
import { InspectionView } from "./components/InspectionView";
import { LabelCloud } from "./components/LabelCloud";
import { ModelsPanel } from "./components/ModelsPanel";
import { Overlay, type Side } from "./components/Overlay";
import { PoolPanel } from "./components/PoolPanel";
import { RemoteAnnotate } from "./components/RemoteAnnotate";
import { Stage, type Circle } from "./components/Stage";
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

const ANNOTATE_ON = "jdas-annotate-on";

function loadAnnotateOn(): AnnotateOn {
  try {
    return window.localStorage.getItem(ANNOTATE_ON) === "device" ? "device" : "here";
  } catch {
    return "here";
  }
}

function saveAnnotateOn(on: AnnotateOn) {
  try {
    window.localStorage.setItem(ANNOTATE_ON, on);
  } catch {
    // Private browsing: the choice lasts until the page is loaded again.
  }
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
  const [terms, setTerms] = useState(false);
  const [annotateId, setAnnotateId] = useState<string | null>(null);
  const [annotateProblem, setAnnotateProblem] = useState<string | null>(null);
  // The Labels unticked in Annotate's menu; until the page is loaded again (ADR 0034).
  const [annotateOff, setAnnotateOff] = useState<Set<string>>(new Set());
  // Where Annotate opens, kept in this browser (ADR 0036).
  const [annotateOn, setAnnotateOn] = useState<AnnotateOn>(loadAnnotateOn);
  const [annotateRemote, setAnnotateRemote] = useState(false);
  const chooseAnnotateOn = (on: AnnotateOn) => {
    setAnnotateOn(on);
    saveAnnotateOn(on);
  };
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
  const windowsReason = config.data?.windows.reason ?? null;
  const running = (runs.data ?? []).find((run) => run.state === "running");
  const annotating = (commands.data ?? []).find((c) => c.command === "annotate" && c.exit_code === null);
  const poolBusy = pool?.open_in ? `The Pool is open in ${pool.open_in.command ?? "another jdas command"}` : null;

  const choice = annotateChoice(pool?.labels ?? [], annotateOff);
  const annotate = async () => {
    setAnnotateProblem(null);
    const remote = annotateOn === "device";
    const result = await started(api.POST("/api/commands/annotate", { body: { add_labels: [], redo: [], only_labels: choice.only, remote } }));
    if (!result.ok) return setAnnotateProblem(result.detail);
    setAnnotateId(result.data.id);
    setAnnotateRemote(remote);
    refresh();
  };

  return (
    <>
      <div className={`page ${open || training || terms ? "is-behind" : ""}`}>
        <header className="top">
          <h1>{project.data ? project.data.name : "jdas"}</h1>
          <LabelCloud pool={pool} />
        </header>

        {problem && <ProblemNote problem={problem} />}
        {annotateProblem && <p className="problem" role="alert">{annotateProblem}</p>}

        <Stage
          pool={pool}
          runs={runs.data}
          onOpen={openCircle}
          addToPool={{
            label: "Add to Pool",
            onClick: () => openCircle("pool", true), // straight to every add-to-pool option
            invite: nudge.data?.add_to_pool ? addToPoolInvitation(nudge.data.add_to_pool) : null,
            busy: null,
            disabled: null,
          }}
          annotate={{
            label: "Annotate",
            detail: annotateDetail(choice.detail, annotateOn),
            onClick: annotate,
            busy: annotating ? (annotating.args.includes("--remote") ? "Annotating on a device…" : "Annotating…") : null,
            disabled: annotating
              ? "Annotate is open"
              : ((annotateOn === "here" && windowsReason ? `${windowsReason}; or choose a phone or tablet in ▾` : null) ??
                poolBusy ?? choice.disabled),
            invite: nudge.data?.annotate && choice.only.length === 0 ? annotateInvitation(nudge.data.annotate) : null,
            title: choice.title,
            menu: pool ? (
              <AnnotateLabels labels={pool.labels} off={annotateOff} onChange={setAnnotateOff} on={annotateOn} onOn={chooseAnnotateOn} />
            ) : null,
          }}
          train={{
            label: trainLabel(nudge.data?.train ?? null),
            onClick: () => setTraining(true),
            invite: nudge.data?.train ? trainInvitation(nudge.data.train) : null,
            busy: running ? `Training ${running.name}…` : null,
            disabled: running ? `${running.name} is training; open Models to follow or stop it` : null,
          }}
        />
        <div className="stage-status">
          {/* A session started before the page was loaded again still shows its QR code. */}
          {(annotateId ? annotateRemote : Boolean(annotating?.args.includes("--remote"))) ? (
            <RemoteAnnotate id={annotateId ?? annotating?.id ?? null} onEnd={refresh} />
          ) : (
            <CommandStatus id={annotateId} running="Annotate is open on this computer…" done="Annotate closed." onEnd={refresh} />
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
              <Marked marked={inspected.marked} windowsReason={windowsReason} onStarted={refresh} />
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
              config={config.data}
              onStarted={refresh}
              switchedOff={off}
              changed={changed}
              onSwitch={switchFolders}
              onReset={resetFolders}
              advanced={expanded && open === "pool"}
              onAdvanced={() => setExpanded(true)}
            />
          )}
          {circle === "annotations" && (
            <AnnotationsPanel pool={pool} runs={runs.data} config={config.data} onStarted={refresh} onInspect={showInspection} />
          )}
          {circle === "models" && (
            <ModelsPanel runs={runs.data} config={config.data} poolLabels={pool?.labels} onTrain={() => setTraining(true)} onStarted={refresh} onInspect={showInspection} />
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

      <TrainDialog
        open={training}
        config={config.data}
        labels={pool?.labels}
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
    </>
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
