import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import type { PoolSummary, ReshufflePreview } from "../api/client";
import { answer, bodyOf, requests } from "../test/fakeApi";
import { ReshuffleReserve } from "./PoolPanel";

const PREVIEW_PATH = "/api/reshuffle";
const START = "/api/commands/reshuffle";

const preview: ReshufflePreview = {
  draw: 2, fraction: 0.1, background_ratio: 0.1, into: 12, into_with_boxes: 11, out_of: 9,
  scored_runs: ["001-yolo26m", "002-rf-detr-medium"], warnings: [],
};

function pool(openIn: PoolSummary["open_in"] = null): PoolSummary {
  return { open_in: openIn } as PoolSummary; // the button reads only whether the Pool is open elsewhere
}

/** The preview answers for the settings asked: a share of 0.3 takes 30 images; a Background ratio of 0.5 is refused. */
function reshufflable() {
  answer((r) =>
    r.method === "GET" && r.path === PREVIEW_PATH && r.query.background_ratio === "0.5"
      ? { status: 409, body: { detail: "--reserve-backgrounds 0.5 needs 30 Background images; at most 0.08" } }
      : undefined,
  );
  answer((r) =>
    r.method === "GET" && r.path === PREVIEW_PATH
      ? { body: r.query.fraction === "0.3" ? { ...preview, fraction: 0.3, into: 30, into_with_boxes: 27 } : preview }
      : undefined,
  );
  answer((r) => (r.method === "POST" && r.path === START ? { status: 202, body: { id: "c1" } } : undefined));
  answer((r) => (r.path === "/api/commands/c1" ? { body: { id: "c1", exit_code: null, stdout: "", stderr: "" } } : undefined));
}

async function openDialog(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole("button", { name: "Reshuffle Test reserve" }));
  await user.click(screen.getByRole("button", { name: "Continue…" }));
  await screen.findByRole("dialog");
}

describe("Reshuffle Test reserve", () => {
  test("warns first; Cancel leaves everything as it was", async () => {
    const user = userEvent.setup();
    reshufflable();
    render(<ReshuffleReserve pool={pool()} onStarted={vi.fn()} />);

    await user.click(screen.getByRole("button", { name: "Reshuffle Test reserve" }));
    expect(screen.getByRole("alertdialog", { name: "Reshuffle the Test reserve?" })).toHaveTextContent("cannot be undone");
    await user.click(screen.getByRole("button", { name: "Cancel" }));

    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(requests()).toEqual([]);
  });

  test("then shows what the new draw takes in a dialog, and only reshuffles when confirmed there", async () => {
    const user = userEvent.setup();
    const onStarted = vi.fn();
    reshufflable();
    render(<ReshuffleReserve pool={pool()} onStarted={onStarted} />);

    await user.click(screen.getByRole("button", { name: "Reshuffle Test reserve" }));
    await user.click(screen.getByRole("button", { name: "Continue…" }));

    const dialog = await screen.findByRole("dialog", { name: "Reshuffle into Reserve draw 2?" });
    expect(dialog).toHaveTextContent("12 images (11 with Boxes, 1 Background)");
    expect(dialog).toHaveTextContent("9 images");
    expect(dialog).toHaveTextContent("jdas test will no longer score 001-yolo26m, 002-rf-detr-medium");
    expect(requests("POST", START)).toEqual([]);

    await user.click(screen.getByRole("button", { name: "Reshuffle for good" }));

    expect(bodyOf("POST", START)).toEqual({ fraction: null, background_ratio: null }); // the current settings
    expect(onStarted).toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  test("new settings typed in the dialog recount the draw and are what it reshuffles with", async () => {
    const user = userEvent.setup();
    reshufflable();
    render(<ReshuffleReserve pool={pool()} onStarted={vi.fn()} />);
    await openDialog(user);

    expect(screen.getByLabelText("Share of images with Boxes")).toHaveAttribute("placeholder", "0.1");
    await user.type(screen.getByLabelText("Share of images with Boxes"), "0.3");

    const dialog = screen.getByRole("dialog");
    await vi.waitFor(() => expect(dialog).toHaveTextContent("30 images (27 with Boxes, 3 Background)"));
    expect(requests("GET", PREVIEW_PATH).at(-1)?.query).toEqual({ fraction: "0.3" });
    await user.click(screen.getByRole("button", { name: "Reshuffle for good" }));

    expect(bodyOf("POST", START)).toEqual({ fraction: 0.3, background_ratio: null });
  });

  test("a setting out of range, or one refused, cannot be reshuffled with", async () => {
    const user = userEvent.setup();
    reshufflable();
    render(<ReshuffleReserve pool={pool()} onStarted={vi.fn()} />);
    await openDialog(user);
    const confirm = screen.getByRole("button", { name: "Reshuffle for good" });

    await user.type(screen.getByLabelText("Share of images with Boxes"), "1.5");
    expect(screen.getByRole("alert")).toHaveTextContent("must be at least 0 and below 1");
    expect(confirm).toBeDisabled();

    await user.clear(screen.getByLabelText("Share of images with Boxes"));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(confirm).toBeEnabled(); // back to the settings shown

    await user.type(screen.getByLabelText("Background ratio"), "0.5");
    expect(await screen.findByRole("alert", {}, { timeout: 2000 })).toHaveTextContent("needs 30 Background images");
    expect(confirm).toBeDisabled();
    expect(requests("POST", START)).toEqual([]);
  });

  test("the same share of the Background images can be chosen instead of a Background ratio (ADR 0037)", async () => {
    const user = userEvent.setup();
    answer((r) =>
      r.method === "GET" && r.path === PREVIEW_PATH && r.query.background_ratio === "proportional"
        ? { body: { ...preview, background_ratio: "proportional", into: 15 } }
        : undefined,
    );
    reshufflable();
    render(<ReshuffleReserve pool={pool()} onStarted={vi.fn()} />);
    await openDialog(user);

    await user.click(screen.getByLabelText("Same share of the Background images, from now on"));

    const dialog = screen.getByRole("dialog");
    expect(screen.getByLabelText("Background ratio")).toBeDisabled();
    await vi.waitFor(() => expect(dialog).toHaveTextContent("the same share of Background images"));
    expect(requests("GET", PREVIEW_PATH).at(-1)?.query).toEqual({ background_ratio: "proportional" });
    await user.click(screen.getByRole("button", { name: "Reshuffle for good" }));

    expect(bodyOf("POST", START)).toEqual({ fraction: null, background_ratio: "proportional" });
  });

  test("a proportional reserve keeps it unless a Background ratio is typed in", async () => {
    const user = userEvent.setup();
    answer((r) =>
      r.method === "GET" && r.path === PREVIEW_PATH && r.query.background_ratio === undefined
        ? { body: { ...preview, background_ratio: "proportional" } }
        : undefined,
    );
    reshufflable();
    render(<ReshuffleReserve pool={pool()} onStarted={vi.fn()} />);
    await openDialog(user);
    const same = screen.getByLabelText("Same share of the Background images, from now on");
    const confirm = screen.getByRole("button", { name: "Reshuffle for good" });
    expect(same).toBeChecked();

    await user.click(same);
    expect(screen.getByRole("alert")).toHaveTextContent("Type a Background ratio");
    expect(confirm).toBeDisabled();

    await user.type(screen.getByLabelText("Background ratio"), "0.2");
    await vi.waitFor(() => expect(confirm).toBeEnabled());
    await user.click(confirm);

    expect(bodyOf("POST", START)).toEqual({ fraction: null, background_ratio: 0.2 });
  });

  test("Cancel in the dialog reshuffles nothing", async () => {
    const user = userEvent.setup();
    reshufflable();
    render(<ReshuffleReserve pool={pool()} onStarted={vi.fn()} />);

    await user.click(screen.getByRole("button", { name: "Reshuffle Test reserve" }));
    await user.click(screen.getByRole("button", { name: "Continue…" }));
    await screen.findByRole("dialog");
    await user.click(screen.getByRole("button", { name: "Cancel" }));

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(requests("POST", START)).toEqual([]);
  });

  test("a refusal is shown under the warning, without a dialog", async () => {
    const user = userEvent.setup();
    answer((r) => (r.path === PREVIEW_PATH ? { status: 409, body: { detail: "jdas test cats 001 is training or testing" } } : undefined));
    render(<ReshuffleReserve pool={pool()} onStarted={vi.fn()} />);

    await user.click(screen.getByRole("button", { name: "Reshuffle Test reserve" }));
    await user.click(screen.getByRole("button", { name: "Continue…" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("jdas test cats 001 is training or testing");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  test("cannot start while the Pool is open in another command", () => {
    render(<ReshuffleReserve pool={pool({ pid: 1, started: null, command: "jdas annotate cats" })} onStarted={vi.fn()} />);

    expect(screen.getByRole("button", { name: "Reshuffle Test reserve" })).toBeDisabled();
  });
});
