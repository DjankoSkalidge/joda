import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, test, vi } from "vitest";
import type { LogEvent } from "../api/client";
import { answer, bodyOf, requests } from "../test/fakeApi";
import { config } from "../test/fixtures";
import { AddToPoolDialog, lastAddFromLog } from "./AddToPoolDialog";

const ADD = "/api/commands/add-to-pool";
const PROJECT = "/home/someone/cats";

function startable() {
  answer((r) => (r.method === "POST" && r.path === ADD ? { status: 202, body: { id: "c1" } } : undefined));
}

function dialog(props: { events?: LogEvent[]; onStarted?: (id: string) => void } = {}) {
  return (
    <AddToPoolDialog open config={config} project={PROJECT} events={props.events} onClose={vi.fn()}
      onStarted={props.onStarted ?? vi.fn()} />
  );
}

async function fillSimple(user: ReturnType<typeof userEvent.setup>) {
  await user.type(screen.getByLabelText("Source folder: the photos and videos to pick from"), "/photos");
  await user.type(screen.getByLabelText("How many pictures"), "200");
}

const added = (source: string, wanted: number) => ({ event: "add-to-pool", source, wanted }) as LogEvent;

beforeEach(() => window.localStorage.clear());

describe("the Add to Pool dialog", () => {
  test("sends the folder and how many, and leaves every option at its default to the command", async () => {
    const user = userEvent.setup();
    startable();
    const onStarted = vi.fn();
    render(dialog({ onStarted }));
    await fillSimple(user);
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));

    expect(bodyOf("POST", ADD)).toEqual({
      source: "/photos", count: 200, types: null, share_type: null, seed: null, min_size: null, filter_blur: null,
      frame_gap: null, max_frames_per_video: null, ignore: [], ignore_folder: [],
    });
    expect(onStarted).toHaveBeenCalledWith("c1");
  });

  test("a choice other than the default is sent; the default is left to the command", async () => {
    const user = userEvent.setup();
    startable();
    render(dialog());
    await fillSimple(user);
    await user.selectOptions(screen.getByLabelText("Divide the picks among folders"), "square");
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));

    expect(bodyOf("POST", ADD)).toMatchObject({ share_type: "square", types: null });
  });

  test("sends every advanced option typed", async () => {
    const user = userEvent.setup();
    startable();
    render(dialog());
    await fillSimple(user);
    await user.click(screen.getByText("Advanced"));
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

  test("with images only, the video fields are greyed out and not sent", async () => {
    const user = userEvent.setup();
    startable();
    render(dialog());
    await fillSimple(user);
    await user.click(screen.getByText("Advanced"));
    await user.type(screen.getByLabelText("Seconds between frames of a video"), "30");
    await user.selectOptions(screen.getByLabelText("Pick from"), "images");

    expect(screen.getByLabelText("Seconds between frames of a video")).toBeDisabled();
    expect(screen.getByLabelText("Frames per video, at most")).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));
    expect(bodyOf("POST", ADD)).toMatchObject({ types: "images", frame_gap: null, max_frames_per_video: null });
  });

  test("every field explains itself in a tip", () => {
    render(dialog());
    expect(screen.getByLabelText("Seed")).toHaveAccessibleDescription(/seed from its Manifest/);
    expect(screen.getByLabelText("How many pictures")).toHaveAccessibleDescription(/The most pictures to add/);
  });

  test("a refused request shows why, and nothing starts", async () => {
    const user = userEvent.setup();
    answer((r) => (r.path === ADD ? { status: 409, body: { detail: "the Pool is open in annotate" } } : undefined));
    const onStarted = vi.fn();
    render(dialog({ onStarted }));
    await fillSimple(user);
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("the Pool is open in annotate");
    expect(onStarted).not.toHaveBeenCalled();
    expect(requests("GET")).toEqual([]);
  });
});

describe("remembering the last Add to Pool", () => {
  test("a dialog opened later starts with the last values added from this browser, but not the seed", async () => {
    const user = userEvent.setup();
    startable();
    const { unmount } = render(dialog());
    await fillSimple(user);
    await user.selectOptions(screen.getByLabelText("Pick from"), "images");
    await user.click(screen.getByText("Advanced"));
    await user.type(screen.getByLabelText("Seed"), "7");
    await user.type(screen.getByLabelText("Skip folders named"), "screens*");
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));
    unmount();

    render(dialog({ events: [added("/elsewhere", 50)] }));

    expect(screen.getByLabelText("Source folder: the photos and videos to pick from")).toHaveValue("/photos");
    expect(screen.getByLabelText("How many pictures")).toHaveValue(200);
    expect(screen.getByLabelText("Pick from")).toHaveValue("images");
    expect(screen.getByLabelText("Skip folders named")).toHaveValue("screens*");
    expect(screen.getByLabelText("Seed")).toHaveValue(null);
  });

  test("a refused request is not remembered", async () => {
    const user = userEvent.setup();
    answer((r) => (r.path === ADD ? { status: 409, body: { detail: "busy" } } : undefined));
    const { unmount } = render(dialog());
    await fillSimple(user);
    await user.click(screen.getByRole("button", { name: "Add to Pool" }));
    await screen.findByRole("alert");
    unmount();

    render(dialog());
    expect(screen.getByLabelText("How many pictures")).toHaveValue(null);
  });

  test("with nothing from this browser, it starts from the newest add-to-pool in the Project log", () => {
    render(dialog({ events: [added("/old", 10), added("/photos/2026", 300)] }));

    expect(screen.getByLabelText("Source folder: the photos and videos to pick from")).toHaveValue("/photos/2026");
    expect(screen.getByLabelText("How many pictures")).toHaveValue(300);
  });

  test("the Project log gives the source folder and count only", () => {
    expect(lastAddFromLog([])).toBeNull();
    expect(lastAddFromLog([added("/photos", 0)])).toEqual({ source: "/photos", count: "" });
    expect(lastAddFromLog([{ event: "train" } as LogEvent])).toBeNull();
  });
});
