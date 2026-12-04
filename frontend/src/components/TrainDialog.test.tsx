import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { answer, bodyOf } from "../test/fakeApi";
import { config } from "../test/fixtures";
import { TrainDialog } from "./TrainDialog";

const TRAIN = "/api/commands/train";

function dialog(props: { labels?: string[]; withoutFolders?: string[] | null; attributes?: Record<string, string[]> } = {}) {
  answer((r) => (r.method === "POST" && r.path === TRAIN ? { status: 202, body: { id: "c1", run: "004-yolo26m" } } : undefined));
  const onStarted = vi.fn();
  render(
    <TrainDialog
      open
      config={config}
      labels={props.labels ?? ["cat", "dog"]}
      attributes={props.attributes}
      withoutFolders={props.withoutFolders ?? null}
      folderCount={3}
      onShowFolders={vi.fn()}
      onClose={vi.fn()}
      onStarted={onStarted}
    />,
  );
  return { user: userEvent.setup(), onStarted };
}

const optionsSent = () => (bodyOf("POST", TRAIN) as { options: Record<string, unknown> }).options;
const start = (user: ReturnType<typeof userEvent.setup>) => user.click(screen.getByRole("button", { name: "Start training" }));

describe("the Train dialog", () => {
  test("untouched, it sends the family and leaves every setting to train", async () => {
    const { user, onStarted } = dialog();
    await start(user);

    expect(bodyOf("POST", TRAIN)).toMatchObject({
      family: "yolo", model: null, only_labels: null, without_folders: null, val: null, seed: null,
    });
    expect(optionsSent()).toEqual({}); // toMatchObject would let any options through
    expect(bodyOf("POST", TRAIN)).toMatchObject({ by_attribute: {} });
    expect(onStarted).toHaveBeenCalledWith("004-yolo26m");
  });

  test("only the settings typed are sent", async () => {
    const { user } = dialog();
    await user.type(screen.getByLabelText("Epochs"), "200");
    await start(user);

    expect(optionsSent()).toEqual({ epochs: 200 });
  });

  test("lr0 waits for an optimizer other than auto, which would ignore it", async () => {
    const { user } = dialog();
    const lr0 = screen.getByLabelText("Learning rate (lr0)");
    expect(lr0).toBeDisabled();
    expect(lr0).toHaveAttribute("placeholder", "choose an Optimizer first");

    await user.selectOptions(screen.getByLabelText("Optimizer"), "AdamW");
    await user.type(lr0, "0.001");
    await start(user);
    expect(optionsSent()).toEqual({ optimizer: "AdamW", lr0: 0.001 });
  });

  test("an lr0 typed before going back to auto is not sent", async () => {
    const { user } = dialog();
    await user.selectOptions(screen.getByLabelText("Optimizer"), "SGD");
    await user.type(screen.getByLabelText("Learning rate (lr0)"), "0.01");
    await user.selectOptions(screen.getByLabelText("Optimizer"), "");
    await start(user);

    expect(optionsSent()).toEqual({});
  });

  test("a family that names its own optimizer offers lr0 at once, with the family's value shown", async () => {
    const { user } = dialog();
    await user.click(screen.getByRole("radio", { name: /RT-DETR/ }));

    const lr0 = screen.getByLabelText("Learning rate (lr0)");
    expect(lr0).toBeEnabled();
    expect(lr0).toHaveAttribute("placeholder", "0.0001");
  });

  test("unticking a Label trains on the others only (ADR 0017)", async () => {
    const { user } = dialog({ labels: ["cat", "dog", "bird"] });
    await user.click(screen.getByRole("checkbox", { name: "dog" }));
    await start(user);

    expect(bodyOf("POST", TRAIN)).toMatchObject({ only_labels: ["cat", "bird"] });
  });

  test("with every Label unticked there is nothing to train", async () => {
    const { user } = dialog();
    await user.click(screen.getByRole("checkbox", { name: "cat" }));
    await user.click(screen.getByRole("checkbox", { name: "dog" }));

    expect(screen.getByRole("button", { name: "Start training" })).toBeDisabled();
  });

  test("Source folders switched off in the Pool are sent and shown (ADR 0028)", async () => {
    const { user } = dialog({ withoutFolders: ["/photos/2023"] });
    expect(screen.getByText(/Without 1 of 3 Source folders/)).toBeInTheDocument();
    await start(user);

    expect(bodyOf("POST", TRAIN)).toMatchObject({ without_folders: ["/photos/2023"] });
  });

  test("RF-DETR offers only the settings it takes, with its own defaults (ADR 0031)", async () => {
    const { user } = dialog();
    await user.click(screen.getByRole("radio", { name: /RF-DETR/ }));

    expect(screen.queryByLabelText("Optimizer")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Learning rate (lr0)")).toBeEnabled(); // no optimizer auto to wait for
    expect(screen.getByLabelText("Epochs")).toHaveAttribute("placeholder", "100");
    expect(screen.getByLabelText("Batch")).toHaveAttribute("placeholder", "auto: the most that fits");
    expect(screen.getByLabelText("Batch")).toHaveAttribute("min", "1"); // no share of GPU memory
    expect(screen.getByRole("option", { name: /a \.pth file/ })).toBeInTheDocument();
  });

  test("RF-DETR's image size follows the model chosen", async () => {
    const { user } = dialog();
    await user.click(screen.getByRole("radio", { name: /RF-DETR/ }));
    expect(screen.getByLabelText("Image size")).toHaveAttribute("placeholder", "576");

    await user.selectOptions(screen.getByLabelText("Model"), "rf-detr-nano");
    expect(screen.getByLabelText("Image size")).toHaveAttribute("placeholder", "384");
  });

  test("a setting typed for one family is not sent for one that does not take it", async () => {
    const { user } = dialog();
    await user.selectOptions(screen.getByLabelText("Optimizer"), "SGD");
    await user.click(screen.getByRole("radio", { name: /RF-DETR/ }));
    await user.type(screen.getByLabelText("Epochs"), "50");
    await start(user);

    expect(bodyOf("POST", TRAIN)).toMatchObject({ family: "rf-detr" });
    expect(optionsSent()).toEqual({ epochs: 50 });
  });

  test("a setting's help is its field's description, shown on hover", () => {
    dialog();
    expect(screen.getByLabelText("Epochs")).toHaveAccessibleDescription("Train at most N epochs.");
  });

  test("trains a Label by one of its Attributes: a class per Choice (ADR 0050)", async () => {
    const { user } = dialog({ attributes: { cat: ["size", "pose"], dog: [] } });
    expect(screen.queryByLabelText("dog's classes")).toBeNull(); // no Attributes: always one class

    await user.selectOptions(screen.getByLabelText("cat's classes"), "by pose");
    await start(user);

    expect(bodyOf("POST", TRAIN)).toMatchObject({ by_attribute: { cat: "pose" } });
  });
});
