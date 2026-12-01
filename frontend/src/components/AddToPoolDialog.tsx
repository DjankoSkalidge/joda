import { useEffect, useRef, useState } from "react";
import { api, started, type AddToPoolRequest, type Config, type LogEvent, type PoolSummary } from "../api/client";
import { floatOrNull, intOrNull, listOf } from "../numbers";
import { FolderField } from "./FolderField";
import { LabelTip, tipId } from "./LabelTip";

/** What each field does, shown on hover (from the add-to-pool --help). */
const TIPS = {
  source: "The folder to pick from, subfolders included. Pools inside it are never picked from.",
  count: "The most pictures to add; fewer, with a warning, when the folder runs out of usable ones.",
  types: "Photos, frames from videos, or both. A video counts as one item, giving one frame, until every item has been picked once.",
  share:
    "Equally: every folder holding pictures gets the same number. Square root: big folders get more, but far less than their size says. Not at all: one pile, picked from at random.",
  minSize: "Skip images and videos whose shorter side is under this many pixels.",
  seed: "Repeat an earlier selection with the seed from its Manifest. Empty picks a new one and records it.",
  blur: "Skip pictures blurrier than the threshold; higher is stricter.",
  frameGap:
    "Frames of one video lie at least this many seconds apart, so a clip under about 1.25 times this gives one frame. Counts earlier additions too.",
  maxFrames: "The most frames one video gives, counting earlier additions.",
  ignore: "Filenames or glob patterns never to pick, comma-separated, e.g. IMG_*, car.png. Case-insensitive.",
  ignoreFolder: "Skip every folder whose name matches, at any depth, with everything inside it; comma-separated glob patterns.",
};
const IMAGES_ONLY = "Only for video frames; Pick from is set to images.";

const SHARE_WORDS: Record<string, string> = {
  equal: "equally per folder",
  square: "by the square root of each folder's size",
  random: "not at all: all pictures together",
};

type Types = AddToPoolRequest["types"] & string;
type ShareType = AddToPoolRequest["share_type"] & string;

/** The form's values as typed: what is remembered for the next time, the seed left out (it would repeat the picks). */
export type AddValues = {
  source: string; count: string; types: string; shareType: string; minSize: string; frameGap: string;
  maxFrames: string; blurOn: boolean; blur: string; ignore: string; ignoreFolder: string;
};

const STORE = "jdas.addToPool.";

/** The values of the last Add to Pool from this browser, for the Project at `project`; null when there are none. */
export function loadAddValues(project: string): Partial<AddValues> | null {
  try {
    const value: unknown = JSON.parse(window.localStorage.getItem(STORE + project) ?? "null");
    return value && typeof value === "object" ? (value as Partial<AddValues>) : null;
  } catch {
    return null;
  }
}

function saveAddValues(project: string, values: AddValues): void {
  try {
    window.localStorage.setItem(STORE + project, JSON.stringify(values));
  } catch {
    // Private browsing: remembered until the page is loaded again, as the dialog stays mounted.
  }
}

/** What the newest add-to-pool in the Project log asked for: its source folder and count; the log has no more. */
export function lastAddFromLog(events: LogEvent[] | undefined): Partial<AddValues> | null {
  const last = [...(events ?? [])].reverse().find((e) => e.event === "add-to-pool" && e.source);
  if (!last?.source) return null;
  return { source: last.source, count: last.wanted ? String(last.wanted) : "" };
}

/**
 * The add-to-pool config popup, as Train's and Annotate's (ADR 0044): the folder and how many up front,
 * every other option under Advanced, defaults as placeholders. It starts from the last Add to Pool from
 * this browser, else from the newest one in the Project log, and stays mounted, so its values last.
 */
export function AddToPoolDialog(props: {
  open: boolean;
  config?: Config;
  pool?: PoolSummary;
  /** The Project's path, which the remembered values are kept under. */
  project: string | null;
  events?: LogEvent[];
  onClose: () => void;
  onStarted: (id: string) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const defaults = props.config?.add_to_pool;
  const windowsReason = props.config?.windows.reason ?? null;
  const [values, setValues] = useState<AddValues>(() => blank(defaults));
  const [seed, setSeed] = useState("");
  const [filledFor, setFilledFor] = useState<string | null>(null); // the Project the values were filled in for
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const set = <K extends keyof AddValues>(key: K, value: AddValues[K]) => setValues((now) => ({ ...now, [key]: value }));

  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    if (props.open && !element.open) element.showModal();
    if (!props.open && element.open) element.close();
  }, [props.open]);

  // On opening, once per Project: the last values from this browser, else what the Project log knows.
  const { open, project, events } = props;
  useEffect(() => {
    if (!open || !project || !defaults || filledFor === project) return;
    const last = loadAddValues(project) ?? lastAddFromLog(events);
    setValues({ ...blank(defaults), ...(last ?? {}) });
    setFilledFor(project);
  }, [open, project, events, defaults, filledFor]);

  if (!defaults) return <dialog ref={dialog} className="pool-dialog" onClose={props.onClose} />;
  const busy = props.pool?.open_in ? "The Pool is open in another command" : null;
  const imagesOnly = values.types === "images";
  const anyAdvanced = Boolean(values.minSize || seed || values.frameGap || values.maxFrames || values.blurOn ||
    values.ignore || values.ignoreFolder);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setProblem(null);
    const body: AddToPoolRequest = {
      source: values.source.trim(),
      count: intOrNull(values.count) ?? 0,
      types: values.types === defaults.default_types ? null : (values.types as Types),
      share_type: values.shareType === defaults.default_share_type ? null : (values.shareType as ShareType),
      seed: intOrNull(seed),
      min_size: intOrNull(values.minSize),
      filter_blur: values.blurOn ? (floatOrNull(values.blur) ?? defaults.blur_threshold) : null,
      frame_gap: imagesOnly ? null : floatOrNull(values.frameGap),
      max_frames_per_video: imagesOnly ? null : intOrNull(values.maxFrames),
      ignore: listOf(values.ignore),
      ignore_folder: listOf(values.ignoreFolder),
    };
    setSending(true);
    const result = await started(api.POST("/api/commands/add-to-pool", { body }));
    setSending(false);
    if (!result.ok) return setProblem(result.detail);
    if (props.project) saveAddValues(props.project, values);
    setSeed(""); // a seed repeats an earlier selection once; the next one picks anew
    props.onStarted(result.data.id);
  };

  return (
    <dialog
      ref={dialog}
      className="pool-dialog"
      onClose={props.onClose}
      onClick={(event) => {
        if (event.target === dialog.current) props.onClose(); // a click on the blur around it
      }}
      aria-labelledby="add-title"
    >
      <form className="form" onSubmit={submit}>
        <header className="overlay-head">
          <h2 id="add-title">Add to Pool</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
        <p className="hint">Picks pictures from a folder of photos and videos and copies them into the Pool to annotate.</p>
        <FolderField
          id="source"
          label="Source folder: the photos and videos to pick from"
          value={values.source}
          onChange={(value) => set("source", value)}
          dialogTitle="Choose the folder to pick pictures from"
          windowsReason={windowsReason}
          required
          tip={TIPS.source}
        />
        <div className="field-row">
          <div className="field has-tip">
            <LabelTip id="count" htmlFor="count" label="How many pictures" tip={TIPS.count} />
            <input id="count" type="number" min={1} required value={values.count} onChange={(e) => set("count", e.target.value)} placeholder="e.g. 200" aria-describedby={tipId("count")} />
          </div>
          <div className="field has-tip">
            <LabelTip id="types" htmlFor="types" label="Pick from" tip={TIPS.types} />
            <select id="types" value={values.types} onChange={(e) => set("types", e.target.value)} aria-describedby={tipId("types")}>
              {defaults.types.map((type) => (
                <option key={type} value={type}>
                  {type === "both" ? "images and video frames" : type === "videos" ? "video frames" : "images"}
                </option>
              ))}
            </select>
          </div>
        </div>
        <div className="field has-tip">
          <LabelTip id="share" htmlFor="share" label="Divide the picks among folders" tip={TIPS.share} />
          <select id="share" value={values.shareType} onChange={(e) => set("shareType", e.target.value)} aria-describedby={tipId("share")}>
            {defaults.share_types.map((share) => (
              <option key={share} value={share}>
                {SHARE_WORDS[share] ?? share}
              </option>
            ))}
          </select>
        </div>
        <details className="advanced" open={anyAdvanced || undefined}>
          <summary>Advanced</summary>
          <div className="field-row">
            <div className="field has-tip">
              <LabelTip id="min-size" htmlFor="min-size" label="Smallest side, px" tip={TIPS.minSize} />
              <input id="min-size" type="number" min={1} value={values.minSize} onChange={(e) => set("minSize", e.target.value)} placeholder={String(defaults.min_size)} aria-describedby={tipId("min-size")} />
            </div>
            <div className="field has-tip">
              <LabelTip id="seed" htmlFor="seed" label="Seed" tip={TIPS.seed} />
              <input id="seed" type="number" value={seed} onChange={(e) => setSeed(e.target.value)} placeholder="random, kept in the Manifest" aria-describedby={tipId("seed")} />
            </div>
          </div>
          <div className="field-row">
            <div className="field has-tip">
              <LabelTip id="frame-gap" htmlFor="frame-gap" label="Seconds between frames of a video" tip={imagesOnly ? IMAGES_ONLY : TIPS.frameGap} />
              <input id="frame-gap" type="number" min={0.001} step="any" value={values.frameGap} disabled={imagesOnly} onChange={(e) => set("frameGap", e.target.value)} placeholder={String(defaults.frame_gap)} aria-describedby={tipId("frame-gap")} />
            </div>
            <div className="field has-tip">
              <LabelTip id="max-frames" htmlFor="max-frames" label="Frames per video, at most" tip={imagesOnly ? IMAGES_ONLY : TIPS.maxFrames} />
              <input id="max-frames" type="number" min={1} value={values.maxFrames} disabled={imagesOnly} onChange={(e) => set("maxFrames", e.target.value)} placeholder={String(defaults.max_frames_per_video)} aria-describedby={tipId("max-frames")} />
            </div>
          </div>
          <div className="field has-tip">
            <LabelTip
              id="blur"
              label={
                <label className="check">
                  <input type="checkbox" checked={values.blurOn} onChange={(e) => set("blurOn", e.target.checked)} aria-describedby={tipId("blur")} /> Skip blurry pictures
                </label>
              }
              tip={TIPS.blur}
            />
            {values.blurOn && (
              <input
                aria-label="Blur threshold; higher is stricter"
                type="number"
                min={0}
                step="any"
                value={values.blur}
                onChange={(e) => set("blur", e.target.value)}
                placeholder={`threshold ${defaults.blur_threshold}; higher is stricter`}
              />
            )}
          </div>
          <div className="field has-tip">
            <LabelTip id="ignore" htmlFor="ignore" label="Never pick these files" tip={TIPS.ignore} />
            <input id="ignore" type="text" value={values.ignore} onChange={(e) => set("ignore", e.target.value)} placeholder="none; e.g. IMG_*, car.png" aria-describedby={tipId("ignore")} />
          </div>
          <div className="field has-tip">
            <LabelTip id="ignore-folder" htmlFor="ignore-folder" label="Skip folders named" tip={TIPS.ignoreFolder} />
            <input id="ignore-folder" type="text" value={values.ignoreFolder} onChange={(e) => set("ignoreFolder", e.target.value)} placeholder="none; e.g. screens*, tmp" aria-describedby={tipId("ignore-folder")} />
          </div>
        </details>
        {problem && <p className="hint is-problem" role="alert">{problem}</p>}
        <div className="button-row end">
          <button type="button" className="ghost" onClick={props.onClose}>Cancel</button>
          <button type="submit" className="primary" disabled={sending || busy !== null} title={busy ?? undefined}>
            Add to Pool
          </button>
        </div>
      </form>
    </dialog>
  );
}

function blank(defaults: Config["add_to_pool"] | undefined): AddValues {
  return {
    source: "", count: "", types: defaults?.default_types ?? "both", shareType: defaults?.default_share_type ?? "equal",
    minSize: "", frameGap: "", maxFrames: "", blurOn: false, blur: "", ignore: "", ignoreFolder: "",
  };
}
