// The Dashboard: three circles (Pool → Annotations → Models) with the steps between them, project
// details and log below, and an overlay per circle (dashboard_design/design.md).
import { useCallback, useState } from "react";
import { api, problemOf, started, type Command, type Config, type LogEvent, type Nudge, type Problem, type ProjectSummary, type RunSummary, type Session } from "./api/client";
import { AnnotationsPanel } from "./components/AnnotationsPanel";
import { BottomPanels } from "./components/BottomPanels";
import { CommandStatus } from "./components/CommandStatus";
import { LabelCloud } from "./components/LabelCloud";
import { ModelsPanel } from "./components/ModelsPanel";
import { Overlay, type Side } from "./components/Overlay";
import { PoolPanel } from "./components/PoolPanel";
import { Stage, type Circle } from "./components/Stage";
import { TrainDialog } from "./components/TrainDialog";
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
async function loadNudge() {
  const { data, error, response } = await api.GET("/api/nudge");
  // Wrapped: usePoll keeps the last data when the next is null, and a Nudge must go away.
  return response.ok ? { data: { nudge: data ?? null } } : { problem: problemOf(response, error) };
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
  const nudge = usePoll<{ nudge: Nudge | null }>(loadNudge, 5);
  const config = usePoll<Config>(loadConfig, 300);
  const session = usePoll<Session>(loadSession, 30);
  const problem = project.problem ?? runs.problem ?? config.problem;

  const [open, setOpen] = useState<Circle | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [training, setTraining] = useState(false);
  const [annotateId, setAnnotateId] = useState<string | null>(null);
  const [annotateProblem, setAnnotateProblem] = useState<string | null>(null);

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

  const close = useCallback(() => setOpen(null), []);
  const openCircle = (circle: Circle) => {
    setExpanded(false);
    setOpen(circle);
  };

  const pool = project.data?.pool;
  const windowsReason = config.data?.windows.reason ?? null;
  const running = (runs.data ?? []).find((run) => run.state === "running");
  const annotating = (commands.data ?? []).find((c) => c.command === "annotate" && c.exit_code === null);
  const poolBusy = pool?.open_in ? `The Pool is open in ${pool.open_in.command ?? "another jdas command"}` : null;

  const annotate = async () => {
    setAnnotateProblem(null);
    const result = await started(api.POST("/api/commands/annotate", { body: { add_labels: [], redo: [] } }));
    if (!result.ok) return setAnnotateProblem(result.detail);
    setAnnotateId(result.data.id);
    refresh();
  };

  return (
    <>
      <div className={`page ${open || training ? "is-behind" : ""}`}>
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
          addToPool={{ label: "Add to Pool", onClick: () => openCircle("pool"), busy: null, disabled: null }}
          annotate={{
            label: "Annotate",
            onClick: annotate,
            busy: annotating ? "Annotating…" : null,
            disabled: annotating ? "Annotate is open" : (windowsReason ?? poolBusy),
          }}
          train={{
            label: !nudge.data?.nudge ? "Train" : nudge.data.nudge.kind === "first_model" ? "Train your first model" : "Train on new data",
            onClick: () => setTraining(true),
            invite: nudge.data?.nudge ? invitation(nudge.data.nudge) : null,
            busy: running ? `Training ${running.name}…` : null,
            disabled: running ? `${running.name} is training; open Models to follow or stop it` : null,
          }}
        />
        <div className="stage-status">
          <CommandStatus id={annotateId} running="Annotate is open on this computer…" done="Annotate closed." onEnd={refresh} />
        </div>

        <BottomPanels
          project={project.data}
          runs={runs.data}
          commands={commands.data}
          events={projectLog.data}
          session={session.data}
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
          {circle === "pool" && <PoolPanel pool={pool} config={config.data} onStarted={refresh} />}
          {circle === "annotations" && (
            <AnnotationsPanel pool={pool} runs={runs.data} config={config.data} onStarted={refresh} />
          )}
          {circle === "models" && (
            <ModelsPanel runs={runs.data} config={config.data} poolLabels={pool?.labels} onTrain={() => setTraining(true)} onStarted={refresh} />
          )}
        </Overlay>
      ))}

      <TrainDialog
        open={training}
        config={config.data}
        labels={pool?.labels}
        onClose={() => setTraining(false)}
        onStarted={() => {
          setTraining(false);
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

/** What the Nudge says under the Train button, and in its tooltip. */
function invitation(nudge: Nudge): { note: string; title: string } {
  if (nudge.kind === "first_model") {
    return {
      note: `Every Label is in ${nudge.images_per_label}+ images`,
      title: `Every Label has Boxes in at least ${nudge.images_per_label} images: enough to train a first model ` +
        "and see where it goes wrong. The Nudge says so again at 50, 100 and 150.",
    };
  }
  const saved = nudge.annotated + nudge.negative;
  const note = `${saved.toLocaleString()} ${saved === 1 ? "image" : "images"} annotated since ${nudge.run}`;
  const parts = [
    `${nudge.annotated.toLocaleString()} saved with Boxes and ${nudge.negative.toLocaleString()} as Negative samples, ` +
      `in ${nudge.sessions} annotate ${nudge.sessions === 1 ? "session" : "sessions"} since ${nudge.run} began ` +
      "(an image saved again counts again).",
  ];
  if (nudge.test_reserve_changed) {
    parts.push(`The Test reserve has changed too, so the new run's scores are not directly comparable with ${nudge.run}'s.`);
  }
  return { note: nudge.test_reserve_changed ? `${note} · new test images` : note, title: parts.join(" ") };
}
