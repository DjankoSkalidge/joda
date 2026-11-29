import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, test, vi } from "vitest";
import type { RunSummary } from "../api/client";
import { answer, bodyOf } from "../test/fakeApi";
import { AnnotateDialog, onlyLabels } from "./AnnotateDialog";

const ANNOTATE = "/api/commands/annotate";
const LABELS = ["cat", "dog", "bird"];

const RUNS = [
  { name: "001-yolo26m", onnx: true, note: null },
  { name: "002-yolo26m", onnx: false, note: null },
  { name: "003-rf-detr-medium", onnx: true, note: "more epochs" },
] as RunSummary[];

function dialog(props: { labels?: string[]; hereReason?: string | null; runs?: RunSummary[] } = {}) {
  answer((r) => (r.method === "POST" && r.path === ANNOTATE ? { status: 202, body: { id: "c1" } } : undefined));
  const onStarted = vi.fn();
  render(
    <AnnotateDialog
      open
      labels={props.labels ?? LABELS}
      runs={props.runs ?? RUNS}
      hereReason={props.hereReason ?? null}
      onClose={vi.fn()}
      onStarted={onStarted}
    />,
  );
  return { user: userEvent.setup(), onStarted };
}

const start = (user: ReturnType<typeof userEvent.setup>) => user.click(screen.getByRole("button", { name: "Start annotating" }));
const remoteSwitch = () => screen.getByRole("switch", { name: "Annotate on a phone or tablet" });

afterEach(() => window.localStorage.clear());

describe("the Labels Annotate checks (ADR 0034)", () => {
  test("all ticked is an ordinary session", () => {
    expect(onlyLabels(LABELS, new Set())).toEqual([]);
  });

  test("some ticked are sent in Label set order, and a Label added later starts ticked", () => {
    expect(onlyLabels([...LABELS, "fox"], new Set(["dog"]))).toEqual(["cat", "bird", "fox"]);
  });
});

describe("the Annotate dialog (ADR 0044)", () => {
  test("untouched, it starts an ordinary session on this computer", async () => {
    const { user, onStarted } = dialog();
    await start(user);

    expect(bodyOf("POST", ANNOTATE)).toEqual({ add_labels: [], redo: [], only_labels: [], remote: false, suggest_from: null });
    expect(onStarted).toHaveBeenCalledWith("c1", false);
  });

  test("unticking Labels checks the images for the others only; none ticked cannot start", async () => {
    const { user } = dialog();
    await user.click(screen.getByRole("checkbox", { name: "cat" }));
    await user.click(screen.getByRole("checkbox", { name: "bird" }));
    await start(user);
    expect(bodyOf("POST", ANNOTATE)).toMatchObject({ only_labels: ["dog"] });

    await user.click(screen.getByRole("checkbox", { name: "dog" }));
    expect(screen.getByRole("button", { name: "Start annotating" })).toBeDisabled();
  });

  test("a single Label has no Labels to choose", () => {
    dialog({ labels: ["cat"] });
    expect(screen.queryByRole("checkbox", { name: "cat" })).not.toBeInTheDocument();
  });

  test("the remote switch starts a session for a device, and is remembered in this browser", async () => {
    const { user, onStarted } = dialog();
    await user.click(remoteSwitch());
    await start(user);

    expect(bodyOf("POST", ANNOTATE)).toMatchObject({ remote: true });
    expect(onStarted).toHaveBeenCalledWith("c1", true);
    expect(window.localStorage.getItem("jdas-annotate-on")).toBe("device");
  });

  test("a run with an ONNX model can suggest Boxes, newest first (ADR 0045)", async () => {
    const { user } = dialog();
    const suggest = screen.getByRole("combobox", { name: "Suggest Boxes from" });
    expect([...suggest.querySelectorAll("option")].map((o) => o.textContent)).toEqual([
      "No Suggestions", "003-rf-detr-medium — more epochs", "001-yolo26m",
    ]);

    await user.selectOptions(suggest, "001-yolo26m");
    await start(user);
    expect(bodyOf("POST", ANNOTATE)).toMatchObject({ suggest_from: "001-yolo26m" });
  });

  test("without a run to suggest from, there is nothing to choose", () => {
    dialog({ runs: [] });
    expect(screen.queryByRole("combobox", { name: "Suggest Boxes from" })).not.toBeInTheDocument();
  });

  test("without a display here, only a device can be chosen", async () => {
    const { user } = dialog({ hereReason: "jdas serve has no display" });
    expect(remoteSwitch()).toBeChecked();
    expect(remoteSwitch()).toBeDisabled();
    await start(user);

    expect(bodyOf("POST", ANNOTATE)).toMatchObject({ remote: true });
  });
});
