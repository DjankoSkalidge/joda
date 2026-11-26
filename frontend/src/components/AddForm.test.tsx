import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { answer, bodyOf, requests } from "../test/fakeApi";
import { config } from "../test/fixtures";
import { AddForm } from "./PoolPanel";

const ADD = "/api/commands/add-to-pool";

function startable() {
  answer((r) => (r.method === "POST" && r.path === ADD ? { status: 202, body: { id: "c1" } } : undefined));
  answer((r) => (r.path === "/api/commands/c1" ? { body: { id: "c1", exit_code: null, stdout: "", stderr: "" } } : undefined));
}

function form(advanced: boolean, onAdvanced = vi.fn()) {
  return <AddForm config={config} advanced={advanced} onAdvanced={onAdvanced} onStarted={vi.fn()} />;
}

async function fillSimple(user: ReturnType<typeof userEvent.setup>) {
  await user.type(screen.getByLabelText("Source folder: the photos and videos to pick from"), "/photos");
  await user.type(screen.getByLabelText("How many pictures"), "200");
}

describe("the narrow form", () => {
  test("sends the simple fields and leaves every other option to the command", async () => {
    const user = userEvent.setup();
    startable();
    render(form(false));
    await fillSimple(user);
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));

    expect(bodyOf("POST", ADD)).toEqual({
      source: "/photos", count: 200, types: null, share_type: null, seed: null, min_size: null, filter_blur: null,
      frame_gap: null, max_frames_per_video: null, ignore: [], ignore_folder: [],
    });
  });

  test("a choice other than the default is sent; the default is left to the command", async () => {
    const user = userEvent.setup();
    startable();
    render(form(false));
    await fillSimple(user);
    await user.selectOptions(screen.getByLabelText("Divide the picks among folders"), "square");
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));

    expect(bodyOf("POST", ADD)).toMatchObject({ share_type: "square", types: null });
  });

  test("shows no advanced field, and Advanced settings pulls the panel out", async () => {
    const user = userEvent.setup();
    const onAdvanced = vi.fn();
    render(form(false, onAdvanced));

    expect(screen.queryByLabelText("Seed")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Advanced settings" }));
    expect(onAdvanced).toHaveBeenCalledOnce();
  });
});

describe("the advanced form", () => {
  test("sends every option typed", async () => {
    const user = userEvent.setup();
    startable();
    render(form(true));
    await fillSimple(user);
    await user.type(screen.getByLabelText("Seed"), "7");
    await user.type(screen.getByLabelText("Smallest side, px"), "200");
    await user.type(screen.getByLabelText("Seconds between frames of a video"), "30");
    await user.type(screen.getByLabelText("Frames per video, at most"), "4");
    await user.click(screen.getByLabelText("Skip blurry pictures"));
    await user.type(screen.getByLabelText("Never pick these files"), "IMG_*, car.png");
    await user.type(screen.getByLabelText("Skip folders named"), "screens*");
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));

    expect(bodyOf("POST", ADD)).toMatchObject({
      seed: 7, min_size: 200, frame_gap: 30, max_frames_per_video: 4, filter_blur: config.add_to_pool.blur_threshold,
      ignore: ["IMG_*", "car.png"], ignore_folder: ["screens*"],
    });
  });

  test("has no Advanced settings button; it is already pulled out", () => {
    render(form(true));
    expect(screen.queryByRole("button", { name: "Advanced settings" })).not.toBeInTheDocument();
  });

  test("with images only, the video fields are greyed out and not sent", async () => {
    const user = userEvent.setup();
    startable();
    render(form(true));
    await fillSimple(user);
    await user.type(screen.getByLabelText("Seconds between frames of a video"), "30");
    await user.selectOptions(screen.getByLabelText("Pick from"), "images");

    expect(screen.getByLabelText("Seconds between frames of a video")).toBeDisabled();
    expect(screen.getByLabelText("Frames per video, at most")).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));
    expect(bodyOf("POST", ADD)).toMatchObject({ types: "images", frame_gap: null, max_frames_per_video: null });
  });

  test("every field explains itself in a tip", () => {
    render(form(true));
    expect(screen.getByLabelText("Seed")).toHaveAccessibleDescription(/seed from its Manifest/);
  });
});

describe("switching between the two", () => {
  test("advanced values are cleared when the panel is pushed back; simple ones are kept", async () => {
    const user = userEvent.setup();
    startable();
    const { rerender } = render(form(true));
    await fillSimple(user);
    await user.type(screen.getByLabelText("Seed"), "7");
    await user.click(screen.getByLabelText("Skip blurry pictures"));

    rerender(form(false));
    rerender(form(true));
    expect(screen.getByLabelText("Seed")).toHaveValue(null);
    expect(screen.getByLabelText("Skip blurry pictures")).not.toBeChecked();
    expect(screen.getByLabelText("How many pictures")).toHaveValue(200);

    await user.click(screen.getByRole("button", { name: "Add to Pool" }));
    expect(bodyOf("POST", ADD)).toMatchObject({ source: "/photos", count: 200, seed: null, filter_blur: null });
  });

  test("after adding, the advanced values stay for another run", async () => {
    const user = userEvent.setup();
    startable();
    render(form(true));
    await fillSimple(user);
    await user.type(screen.getByLabelText("Seed"), "7");
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));

    expect(await screen.findByRole("status")).toHaveTextContent("Adding pictures…");
    expect(screen.getByLabelText("Seed")).toHaveValue(7);
  });

  test("the run's status stays when the panel is pushed back", async () => {
    const user = userEvent.setup();
    startable();
    const { rerender } = render(form(true));
    await fillSimple(user);
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));
    await screen.findByRole("status");

    rerender(form(false));
    expect(screen.getByRole("status")).toHaveTextContent("Adding pictures…");
  });

  test("a refused request shows why, and nothing is followed", async () => {
    const user = userEvent.setup();
    answer((r) => (r.path === ADD ? { status: 409, body: { detail: "the Pool is open in annotate" } } : undefined));
    render(form(false));
    await fillSimple(user);
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("the Pool is open in annotate");
    expect(requests("GET")).toEqual([]);
  });
});
