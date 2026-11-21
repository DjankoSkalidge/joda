// A first screen, until the designs arrive: the Pool and the Training runs, polled.
import { api, problemOf, type Problem, type ProjectSummary, type RunSummary } from "./api/client";
import { usePoll, type Polled } from "./usePoll";

async function loadProject(): Promise<Polled<ProjectSummary>> {
  const { data, error, response } = await api.GET("/api/project");
  return data ? { data } : { problem: problemOf(response, error) };
}

async function loadRuns(): Promise<Polled<RunSummary[]>> {
  const { data, error, response } = await api.GET("/api/runs");
  return data ? { data } : { problem: problemOf(response, error) };
}

export function App() {
  const project = usePoll(loadProject, 5);
  const runs = usePoll(loadRuns, 5);
  const problem = project.problem ?? runs.problem;

  return (
    <main>
      <h1>{project.data ? project.data.name : "jdas Dashboard"}</h1>
      {problem && <ProblemNote problem={problem} />}
      {project.data && <PoolCounts project={project.data} />}
      {runs.data && <Runs runs={runs.data} />}
    </main>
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

function PoolCounts({ project }: { project: ProjectSummary }) {
  const { images, test_reserve: reserve } = project.pool;
  const counts: [string, number][] = [
    ["Images", images.total],
    ["Annotated", images.annotated],
    ["Negative samples", images.negative],
    ["Incomplete", images.incomplete],
    ["Unannotated", images.unannotated],
    ["Lost", images.lost],
    ["Reserved for Test", reserve.reserved],
  ];
  return (
    <section>
      <h2>Pool</h2>
      <dl className="counts">
        {counts.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

function Runs({ runs }: { runs: RunSummary[] }) {
  return (
    <section>
      <h2>Training runs</h2>
      {runs.length === 0 ? (
        <p>No Training runs yet.</p>
      ) : (
        <table>
          <thead>
            <tr>
              <th>Run</th>
              <th>State</th>
              <th>Started</th>
              <th>Note</th>
              <th className="number">mAP50</th>
              <th className="number">mAP50-95</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((run) => (
              <tr key={run.name}>
                <td>{run.name}</td>
                <td>
                  <span className={`state state-${run.state}`}>{run.state}</span>
                  {run.error && <div className="error">{run.error}</div>}
                </td>
                <td>{run.date ? new Date(run.date).toLocaleString() : ""}</td>
                <td>{run.note}</td>
                <td className="number">{run.scores?.map50.toFixed(3)}</td>
                <td className="number">{run.scores?.map50_95.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
