import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { answer, bodyOf, requests } from "../test/fakeApi";
import type { LabelAttribute } from "../classMap";
import { config } from "../test/fixtures";
import { TrainDialog } from "./TrainDialog";

const TRAIN = "/api/commands/train";
const PREVIEW = "/api/class-map/preview";
const CAT_ATTRIBUTES = {
  cat: [{ name: "size", choices: ["big", "small"] }, { name: "pose", choices: ["sitting", "lying"] }],
  dog: [],
};

function dialog(props: { labels?: string[]; withoutFolders?: string[] | null; attributes?: Record<string, LabelAttribute[]> } = {}) {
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

  test("Add to queue sends the same request to the Train queue, and names the queued run", async () => {
    const { user, onStarted } = dialog();
    answer((r) => (r.method === "POST" && r.path === "/api/queue" ? { status: 201, body: { id: "q1", name: "005-yolo26m" } } : undefined));
    await user.type(screen.getByLabelText("Epochs"), "200");
    await user.click(screen.getByRole("button", { name: "Add to queue" }));

    expect(bodyOf("POST", "/api/queue")).toMatchObject({ family: "yolo", options: { epochs: 200 } });
    expect(requests("POST", TRAIN)).toEqual([]);
    expect(onStarted).toHaveBeenCalledWith("005-yolo26m");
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
    const { user } = dialog({ attributes: CAT_ATTRIBUTES });
    expect(screen.queryByLabelText("dog's classes")).toBeNull(); // no Attributes: always one class

    await user.selectOptions(screen.getByLabelText("cat's classes"), "by pose");
    await start(user);

    expect(bodyOf("POST", TRAIN)).toMatchObject({ by_attribute: { cat: "pose" } });
  });

  describe("custom classes (ADR 0051)", () => {
    type Map = Record<string, { label: string; values: Record<string, string | string[]> }>;
    /** Ticks or unticks `choice` in the Choices a class takes of an Attribute, as "cat class 2 pose". */
    async function tick(user: ReturnType<typeof userEvent.setup>, cell: string, choice: string) {
      if (!screen.queryByRole("group", { name: `${cell} Choices` })) await user.click(screen.getByLabelText(cell));
      await user.click(within(screen.getByRole("group", { name: `${cell} Choices` })).getByRole("checkbox", { name: choice }));
    }
    /** Previews answer with each class's count and, for cats, the given Boxes in no class. */
    function previewing(unheld: (map: Map) => unknown[] = () => []) {
      answer((r) => {
        if (r.method !== "POST" || r.path !== PREVIEW) return undefined;
        const map = (r.body as { class_map: Map }).class_map;
        const classes = Object.entries(map).map(([name, c]) => ({ name, label: c.label, boxes: 3 }));
        return { body: { problem: null, classes, unheld: unheld(map) } };
      });
    }
    const lastMap = () => (requests("POST", PREVIEW).at(-1)?.body as { class_map: Map }).class_map;

    test("start from the Attribute chosen before, and send the Class map instead of Labels and Attributes", async () => {
      previewing();
      const { user } = dialog({ labels: ["cat", "dog", "bird"], attributes: CAT_ATTRIBUTES });
      await user.click(screen.getByRole("checkbox", { name: "bird" })); // left out: not in the map
      await user.selectOptions(screen.getByLabelText("cat's classes"), "by size");
      await user.selectOptions(screen.getByLabelText("cat's classes"), "custom classes…");

      expect(screen.getByLabelText("cat class 2 name")).toHaveValue("cat_small");
      await tick(user, "cat class 2 pose", "lying");
      await user.clear(screen.getByLabelText("cat class 2 name"));
      await user.type(screen.getByLabelText("cat class 2 name"), "lazy_small_cat");
      await waitFor(() => expect(lastMap()).toHaveProperty("lazy_small_cat"));
      await start(user);

      expect(bodyOf("POST", TRAIN)).toMatchObject({
        only_labels: null, by_attribute: {},
        class_map: {
          cat_big: { label: "cat", values: { size: "big" } },
          lazy_small_cat: { label: "cat", values: { size: "small", pose: "lying" } },
          dog: { label: "dog", values: {} },
        },
      });
      expect(Object.keys((bodyOf("POST", TRAIN) as { class_map: Map }).class_map)).toEqual(
        ["cat_big", "lazy_small_cat", "dog"]); // class-ID order
    });

    test("Boxes in no class stop training, and a click gives them a class", async () => {
      previewing((map) => ("cat_small_sitting" in map ? [] : [{ label: "cat", values: { size: "small", pose: "sitting" }, boxes: 4 }]));
      const { user } = dialog({ attributes: CAT_ATTRIBUTES });
      await user.selectOptions(screen.getByLabelText("cat's classes"), "custom classes…");
      await tick(user, "cat class 2 pose", "lying");

      expect(await screen.findByText(/4 with size=small, pose=sitting/)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Start training" })).toBeDisabled();

      await user.click(screen.getByRole("button", { name: "+ class for these" }));
      expect(screen.getByLabelText("cat class 3 name")).toHaveValue("cat_small_sitting");
      await waitFor(() => expect(screen.getByRole("button", { name: "Start training" })).toBeEnabled());
    });

    test("a class takes several Choices of an Attribute, sent as a list", async () => {
      previewing();
      const { user } = dialog({ attributes: { ...CAT_ATTRIBUTES, cat: [{ name: "breed", choices: ["tabby", "siamese", "persian"] }] } });
      await user.selectOptions(screen.getByLabelText("cat's classes"), "custom classes…");
      await user.click(screen.getByRole("button", { name: "Remove cat class 3" }));
      await tick(user, "cat class 2 breed", "persian");
      await user.clear(screen.getByLabelText("cat class 2 name"));
      await user.type(screen.getByLabelText("cat class 2 name"), "pedigree");

      expect(screen.getByLabelText("cat class 2 breed")).toHaveTextContent("siamese, persian");
      await waitFor(() => expect(lastMap()).toHaveProperty("pedigree"));
      await start(user);

      expect((bodyOf("POST", TRAIN) as { class_map: Map }).class_map).toEqual({
        cat_tabby: { label: "cat", values: { breed: "tabby" } },
        pedigree: { label: "cat", values: { breed: ["siamese", "persian"] } },
        dog: { label: "dog", values: {} },
      });
    });

    test("no Choice ticked is any", async () => {
      previewing();
      const { user } = dialog({ attributes: CAT_ATTRIBUTES });
      await user.selectOptions(screen.getByLabelText("cat's classes"), "custom classes…");
      await tick(user, "cat class 1 size", "big"); // its only Choice, unticked

      expect(screen.getByLabelText("cat class 1 size")).toHaveTextContent("any");
      await waitFor(() => expect(lastMap().cat_big).toEqual({ label: "cat", values: {} }));
    });

    test("Boxes with a value unset point at Sort Boxes, without a button", async () => {
      previewing(() => [{ label: "cat", values: { size: null }, boxes: 2 }]);
      const { user } = dialog({ attributes: CAT_ATTRIBUTES });
      await user.selectOptions(screen.getByLabelText("cat's classes"), "custom classes…");

      expect(await screen.findByText(/set size with Sort Boxes/)).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "+ class for these" })).toBeNull();
    });

    test("two classes of one name are refused on the page, without asking the API", async () => {
      previewing();
      const { user } = dialog({ attributes: CAT_ATTRIBUTES });
      await user.selectOptions(screen.getByLabelText("cat's classes"), "custom classes…");
      await user.clear(screen.getByLabelText("cat class 2 name"));
      await user.type(screen.getByLabelText("cat class 2 name"), "cat_big");

      expect(screen.getByText("Two classes are named cat_big")).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Start training" })).toBeDisabled();
    });

    test("a map the API refuses shows why", async () => {
      answer((r) => (r.method === "POST" && r.path === PREVIEW
        ? { body: { problem: "the classes a and b could both hold one cat Box", classes: [], unheld: [] } } : undefined));
      const { user } = dialog({ attributes: CAT_ATTRIBUTES });
      await user.selectOptions(screen.getByLabelText("cat's classes"), "custom classes…");

      expect(await screen.findByText(/could both hold one cat Box/)).toBeInTheDocument();
    });
  });
});
