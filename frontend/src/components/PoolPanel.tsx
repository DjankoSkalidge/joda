import { useEffect, useState } from "react";
import { api, started, type AddToPoolRequest, type Config, type PoolSummary, type ReshufflePreview, type ReshuffleRequest } from "../api/client";
import { floatOrNull, formatPercent, formatWhen, intOrNull, listOf, usableImages } from "../numbers";
import { ancestors, isLeftOut } from "../sourceFolders";
import { CommandStatus } from "./CommandStatus";
import { FolderField } from "./FolderField";
import { LabelTip, tipId } from "./LabelTip";
import { Modal } from "./Modal";
import { UploadZone, useUploadToPool } from "./UploadDrop";

/** Pool details, and the form that adds pictures to it: the main options, or pulled out every one, defaults shown.

One photo or video dropped anywhere on the panel is added as it is (ADR 0019). */
export function PoolPanel(props: {
  pool?: PoolSummary;
  config?: Config;
  onStarted: () => void;
  switchedOff: string[];
  changed: boolean; // the switches differ from the newest run's choice (a draft kept in this browser)
  onSwitch: (off: string[]) => void;
  onReset: () => void;
  advanced: boolean; // pulled out and open: the add form shows every option (and clears them when it stops)
  onAdvanced: () => void; // pull the panel out
}) {
  const { pool, config, onStarted, advanced } = props;
  const upload = useUploadToPool(pool, onStarted);
  return (
    <div className={`panel-columns${upload.hovering ? " is-drop-target" : ""}`} {...upload.dropHandlers}>
      <section>
        <h3>Pool details</h3>
        {pool ? <PoolDetails pool={pool} onStarted={onStarted} /> : <p className="muted">…</p>}
        {pool && pool.source_folders.length > 1 && (
          <SourceFolders
            pool={pool}
            off={props.switchedOff}
            changed={props.changed}
            onSwitch={props.onSwitch}
            onReset={props.onReset}
          />
        )}
      </section>
      <section>
        <h3>{advanced ? "Add to Pool · advanced" : "Add to Pool"}</h3>
        <UploadZone upload={upload} />
        {config ? (
          <AddForm config={config} pool={pool} advanced={advanced} onAdvanced={props.onAdvanced} onStarted={onStarted} />
        ) : (
          <p className="muted">…</p>
        )}
      </section>
    </div>
  );
}

function PoolDetails({ pool, onStarted }: { pool: PoolSummary; onStarted: () => void }) {
  const { images, test_reserve: reserve } = pool;
  const rows: [string, number, string?][] = [
    ["Images", images.total],
    ["Annotated, with Boxes", images.annotated],
    ["Background images", images.background, "annotated with zero Boxes"],
    ["Incomplete", images.incomplete, "not checked for every Label yet"],
    ["Unannotated", images.unannotated],
    ...(pool.label_split ? [["To split", images.to_split, `with ${pool.label_split.old} Boxes still to sort`] as [string, number, string]] : []),
    ["Discarded", images.discarded, "never part of a Training set"],
  ];
  return (
    <>
      {pool.open_in && (
        <p className="notice">
          Open in <code>{pool.open_in.command ?? "another jdas command"}</code>
          {pool.open_in.started && <> since {new Date(pool.open_in.started).toLocaleTimeString()}</>}: it cannot
          be added to or annotated until that ends.
        </p>
      )}
      <dl className="stat-list">
        {rows.map(([term, value, hint]) => (
          <div key={term} title={hint}>
            <dt>{term}</dt>
            <dd>{value.toLocaleString()}</dd>
          </div>
        ))}
      </dl>
      <h4>Test reserve</h4>
      <dl className="stat-list">
        <div>
          <dt>Reserved for Test</dt>
          <dd>
            {reserve.reserved.toLocaleString()}
            <span className="muted"> ({reserve.reserved_with_boxes} with Boxes, {reserve.reserved_backgrounds} Background)</span>
          </dd>
        </div>
        <div>
          <dt>Settings</dt>
          <dd>
            {formatPercent(reserve.fraction)} of images with Boxes, {backgroundsWord(reserve.background_ratio)}
          </dd>
        </div>
        {reserve.draw > 1 && (
          <div>
            <dt>Reserve draw</dt>
            <dd>
              {reserve.draw}
              {reserve.drawn && <span className="muted"> (reshuffled {formatWhen(reserve.drawn)})</span>}
            </dd>
          </div>
        )}
        {reserve.undecided > 0 && (
          <div>
            <dt>Not decided yet</dt>
            <dd>{reserve.undecided} (annotate decides them)</dd>
          </div>
        )}
      </dl>
      <ReshuffleReserve pool={pool} onStarted={onStarted} />
      {pool.missing > 0 && (
        <p className="notice">
          {pool.missing} image{pool.missing === 1 ? " is" : "s are"} recorded but no longer in the folder.
        </p>
      )}
      <p className="muted small">{usableImages(pool).toLocaleString()} usable images.</p>
    </>
  );
}

/**
 * Reshuffle the Test reserve (ADR 0035): a warning to confirm, like Delete run, then a dialog with what the
 * new draw takes, where its settings can be changed, to confirm again. Only then does `jdas reshuffle -y` run.
 */
export function ReshuffleReserve(props: { pool: PoolSummary; onStarted: () => void }) {
  const [warning, setWarning] = useState(false);
  const [open, setOpen] = useState(false);
  const [current, setCurrent] = useState<ReshufflePreview | null>(null); // with the current settings
  const [preview, setPreview] = useState<ReshufflePreview | null>(null); // with the settings typed in
  const [previewOf, setPreviewOf] = useState<string | null>(null); // the settings `preview` is for
  const [fraction, setFraction] = useState(""); // empty: the current setting
  const [backgrounds, setBackgrounds] = useState("");
  const [proportional, setProportional] = useState<boolean | null>(null); // null: as the current setting
  const [waiting, setWaiting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [commandId, setCommandId] = useState<string | null>(null);
  const busy = props.pool.open_in ? "The Pool is open in another command" : null;

  // A proportional Background ratio (ADR 0037): the same share of the Background images as of the images with Boxes.
  const nowProportional = current?.background_ratio === "proportional";
  const isProportional = proportional ?? nowProportional;
  const share = floatOrNull(fraction);
  const ratio = floatOrNull(backgrounds);
  const settings: ReshuffleRequest = {
    fraction: share,
    background_ratio: isProportional ? (nowProportional ? null : "proportional") : ratio,
  };
  const needsRatio = !isProportional && nowProportional && ratio === null; // no share of its own to keep
  const invalid = [share, isProportional ? null : ratio].some((v) => v !== null && !(v >= 0 && v < 1));
  const key = JSON.stringify(settings);

  const showPreview = async () => {
    setProblem(null);
    setWaiting(true);
    const result = await started(api.GET("/api/reshuffle"));
    setWaiting(false);
    if (!result.ok) return setProblem(result.detail);
    setWarning(false);
    setCurrent(result.data);
    setPreview(result.data);
    setPreviewOf(JSON.stringify({ fraction: null, background_ratio: null }));
    setOpen(true);
  };

  // A setting typed in: what the draw would take with it, once typing pauses.
  useEffect(() => {
    if (!open) return;
    if (needsRatio) return setProblem("Type a Background ratio, or keep the same share of the Background images");
    if (key === previewOf) return setProblem(null); // back to the settings shown
    if (invalid) return setProblem("The share and the Background ratio must be at least 0 and below 1");
    setProblem(null);
    let stale = false;
    const timer = window.setTimeout(async () => {
      const { fraction, background_ratio } = JSON.parse(key) as typeof settings;
      const query = { fraction: fraction ?? undefined, background_ratio: background_ratio ?? undefined };
      const result = await started(api.GET("/api/reshuffle", { params: { query } }));
      if (stale) return;
      if (!result.ok) return setProblem(result.detail);
      setPreview(result.data);
      setPreviewOf(key);
    }, 300);
    return () => {
      stale = true;
      window.clearTimeout(timer);
    };
  }, [open, key, previewOf, invalid, needsRatio]);

  const reshuffle = async () => {
    setProblem(null);
    setWaiting(true);
    const result = await started(api.POST("/api/commands/reshuffle", { body: settings }));
    setWaiting(false);
    if (!result.ok) return setProblem(result.detail);
    close();
    setCommandId(result.data.id);
    props.onStarted();
  };

  const close = () => {
    setWarning(false);
    setOpen(false);
    setCurrent(null);
    setPreview(null);
    setPreviewOf(null);
    setFraction("");
    setBackgrounds("");
    setProportional(null);
    setProblem(null);
  };

  const upToDate = preview !== null && previewOf === key && !invalid && !needsRatio && problem === null;
  return (
    <div className="reshuffle">
      {!warning || busy ? (
        <button type="button" className="danger" onClick={() => setWarning(true)} disabled={busy !== null || waiting}
          title={busy ?? "Draw a new Test reserve from the annotated images not reserved now"}>
          Reshuffle Test reserve
        </button>
      ) : (
        <div className="confirm" role="alertdialog" aria-label="Reshuffle the Test reserve?">
          <p>
            <strong>Reshuffle the Test reserve?</strong> The images reserved now go to train and val, and a new
            reserve is drawn from the others. Runs trained before it can no longer be tested; their own scores are
            kept. This cannot be undone.
          </p>
          <div className="button-row">
            <button type="button" className="danger" onClick={showPreview} disabled={waiting}>
              {waiting ? "Looking…" : "Continue…"}
            </button>
            <button type="button" onClick={close} disabled={waiting}>
              Cancel
            </button>
          </div>
        </div>
      )}
      {problem && !open && <p className="hint is-problem" role="alert">{problem}</p>}
      {open && current && preview && (
        <Modal open className="pick-dialog reshuffle-dialog" labelledBy="reshuffle-title" onClose={close}>
          <div className="form">
            <header className="overlay-head">
              <h2 id="reshuffle-title">Reshuffle into Reserve draw {preview.draw}?</h2>
              <button type="button" className="ghost" onClick={close} aria-label="Close">✕</button>
            </header>
            <div className="field-row">
              <div className="field">
                <label htmlFor="reshuffle-fraction">Share of images with Boxes</label>
                <input id="reshuffle-fraction" type="number" step="0.01" min={0} max={0.99} value={fraction}
                  onChange={(e) => setFraction(e.target.value)} placeholder={String(current.fraction)} />
              </div>
              <div className="field">
                <label htmlFor="reshuffle-backgrounds">Background ratio</label>
                <input id="reshuffle-backgrounds" type="number" step="0.01" min={0} max={0.99} value={backgrounds}
                  onChange={(e) => setBackgrounds(e.target.value)} disabled={isProportional}
                  placeholder={nowProportional ? "" : String(current.background_ratio)} />
              </div>
            </div>
            <label className="check">
              <input type="checkbox" checked={isProportional} onChange={(e) => setProportional(e.target.checked)} />{" "}
              Same share of the Background images, from now on
            </label>
            <p className="hint">
              Empty keeps the current setting. A Background ratio typed in is refused when there are too few Background
              images; the current one, and the same share, take all there are.
            </p>
            <dl className={`stat-list${upToDate ? "" : " is-stale"}`} aria-busy={!upToDate}>
              <div>
                <dt>Into the Test reserve</dt>
                <dd>
                  {imagesWord(preview.into)}
                  <span className="muted">
                    {" "}({preview.into_with_boxes} with Boxes, {preview.into - preview.into_with_boxes} Background), none
                    reserved now
                  </span>
                </dd>
              </div>
              <div>
                <dt>Out of it, to train and val</dt>
                <dd>{imagesWord(preview.out_of)}</dd>
              </div>
              <div>
                <dt>Settings</dt>
                <dd>
                  {formatPercent(preview.fraction)} of images with Boxes, {backgroundsWord(preview.background_ratio)}
                </dd>
              </div>
            </dl>
            {preview.warnings.map((warning) => (
              <p key={warning} className="hint is-problem">{warning}</p>
            ))}
            {preview.scored_runs.length > 0 && (
              <p className="hint is-problem">
                jdas test will no longer score {preview.scored_runs.join(", ")}:{" "}
                {preview.scored_runs.length === 1 ? "it was" : "they were"} trained under Reserve draw {preview.draw - 1}.
              </p>
            )}
            <p>
              <strong>This cannot be undone.</strong> Which images are drawn is decided when it runs.
            </p>
            {problem && <p className="hint is-problem" role="alert">{problem}</p>}
            <div className="button-row end">
              <button type="button" className="ghost" onClick={close} disabled={waiting}>Cancel</button>
              <button type="button" className="danger" onClick={reshuffle} disabled={waiting || !upToDate}>
                {waiting ? "Reshuffling…" : "Reshuffle for good"}
              </button>
            </div>
          </div>
        </Modal>
      )}
      <CommandStatus id={commandId} running="Reshuffling…" done="Reshuffled." onEnd={props.onStarted} />
    </div>
  );
}

/** "10% Background", or how a proportional Test reserve counts its Background images (ADR 0037). */
function backgroundsWord(ratio: number | "proportional"): string {
  return ratio === "proportional" ? "the same share of Background images" : `${formatPercent(ratio)} Background`;
}

function imagesWord(count: number): string {
  return `${count.toLocaleString()} ${count === 1 ? "image" : "images"}`;
}

/** The Source folders, each switched on or off for the next Training run (ADR 0028). */
function SourceFolders(props: {
  pool: PoolSummary;
  off: string[];
  changed: boolean;
  onSwitch: (off: string[]) => void;
  onReset: () => void;
}) {
  const folders = props.pool.source_folders;
  const from = props.pool.source_folders_from ?? null;
  const { off } = props;
  const leftOut = folders.filter((f) => isLeftOut(f, folders, off));
  const toggle = (path: string) => props.onSwitch(off.includes(path) ? off.filter((p) => p !== path) : [...off, path]);
  return (
    <>
      <h4>Source folders</h4>
      {props.changed ? (
        <p className="hint" title="Kept in this browser until the next Training run from the Pool starts">
          {from ? <>Changed since run <code>{from}</code></> : "Changed"}, kept in this browser.{" "}
          <button type="button" className="link" onClick={props.onReset}>Reset</button>
        </p>
      ) : (
        from && (
          <p className="hint">
            Starting from run <code>{from}</code>'s choice.
          </p>
        )
      )}
      <ul className="source-folders">
        {folders.map((folder) => {
          const depth = ancestors(folder, folders).length;
          const inOff = !off.includes(folder.path) && isLeftOut(folder, folders, off);
          return (
            <li key={folder.path} style={{ paddingLeft: `${depth * 1.1}rem` }}>
              <label className="check" title={inOff ? "Left out with the folder it is in" : folder.path}>
                <input
                  type="checkbox"
                  checked={!isLeftOut(folder, folders, off)}
                  disabled={inOff}
                  onChange={() => toggle(folder.path)}
                />
                <span className="source-folder-name">{folder.name}</span>
              </label>
              <span className="muted small">
                {folder.images.toLocaleString()} · {folder.annotated.toLocaleString()} annotated
              </span>
            </li>
          );
        })}
      </ul>
      <p className="hint">
        {leftOut.length === 0
          ? "The next Training run trains on all of them. Untick one to leave its pictures out of train and val."
          : `The next Training run leaves out ${leftOut.length} of ${folders.length}: their pictures stay out of train and ` +
            "val, but those reserved for Test still score it, so the scores compare with every run."}
      </p>
    </>
  );
}

/** What each field of the advanced form does, shown on hover (from the add-to-pool --help). */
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

/**
 * Adding to the Pool. The narrow panel shows the simple form; pulled out (`advanced`), the same
 * form gains every other option, with dividers and tips. Advanced values live only while the
 * advanced view is open: leaving it clears them, so none is ever sent unseen.
 */
export function AddForm(props: {
  config: Config;
  pool?: PoolSummary;
  advanced: boolean;
  onAdvanced: () => void;
  onStarted: () => void;
}) {
  const { advanced } = props;
  const defaults = props.config.add_to_pool;
  const windowsReason = props.config.windows.reason ?? null;
  const [source, setSource] = useState("");
  const [count, setCount] = useState("");
  const [types, setTypes] = useState(defaults.default_types);
  const [shareType, setShareType] = useState(defaults.default_share_type);
  const [seed, setSeed] = useState("");
  const [minSize, setMinSize] = useState("");
  const [frameGap, setFrameGap] = useState("");
  const [maxFrames, setMaxFrames] = useState("");
  const [blurOn, setBlurOn] = useState(false);
  const [blur, setBlur] = useState("");
  const [ignore, setIgnore] = useState("");
  const [ignoreFolder, setIgnoreFolder] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [commandId, setCommandId] = useState<string | null>(null);
  const [sending, setSending] = useState(false);

  useEffect(() => {
    if (advanced) return;
    setSeed("");
    setMinSize("");
    setFrameGap("");
    setMaxFrames("");
    setBlurOn(false);
    setBlur("");
    setIgnore("");
    setIgnoreFolder("");
  }, [advanced]);

  const busy = props.pool?.open_in ? "The Pool is open in another command" : null;
  const imagesOnly = types === "images";

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setProblem(null);
    const body: AddToPoolRequest = {
      source: source.trim(),
      count: intOrNull(count) ?? 0,
      types: types === defaults.default_types ? null : types,
      share_type: shareType === defaults.default_share_type ? null : shareType,
      seed: intOrNull(seed),
      min_size: intOrNull(minSize),
      filter_blur: blurOn ? (floatOrNull(blur) ?? defaults.blur_threshold) : null,
      frame_gap: imagesOnly ? null : floatOrNull(frameGap),
      max_frames_per_video: imagesOnly ? null : intOrNull(maxFrames),
      ignore: listOf(ignore),
      ignore_folder: listOf(ignoreFolder),
    };
    setSending(true);
    const result = await started(api.POST("/api/commands/add-to-pool", { body }));
    setSending(false);
    if (!result.ok) {
      setProblem(result.detail);
      return;
    }
    setCommandId(result.data.id);
    props.onStarted();
  };

  /** A field's name: with its tip in the advanced form, plain in the narrow one. */
  const name = (id: string, label: string, tip: string) =>
    advanced ? <LabelTip id={id} htmlFor={id} label={label} tip={tip} /> : <label htmlFor={id}>{label}</label>;
  const fieldClass = advanced ? "field has-tip" : "field";
  const described = (id: string) => (advanced ? tipId(id) : undefined);

  return (
    <form className={advanced ? "form ruled" : "form"} onSubmit={submit}>
      <FolderField
        id="source"
        label="Source folder: the photos and videos to pick from"
        value={source}
        onChange={setSource}
        dialogTitle="Choose the folder to pick pictures from"
        windowsReason={windowsReason}
        required
        tip={advanced ? TIPS.source : undefined}
      />
      <div className="field-row">
        <div className={fieldClass}>
          {name("count", "How many pictures", TIPS.count)}
          <input id="count" type="number" min={1} required value={count} onChange={(e) => setCount(e.target.value)} placeholder="e.g. 200" aria-describedby={described("count")} />
        </div>
        <div className={fieldClass}>
          {name("types", "Pick from", TIPS.types)}
          <select id="types" value={types} onChange={(e) => setTypes(e.target.value as typeof types)} aria-describedby={described("types")}>
            {defaults.types.map((type) => (
              <option key={type} value={type}>
                {type === "both" ? "images and video frames" : type === "videos" ? "video frames" : "images"}
              </option>
            ))}
          </select>
        </div>
      </div>
      <div className={fieldClass}>
        {name("share", "Divide the picks among folders", TIPS.share)}
        <select id="share" value={shareType} onChange={(e) => setShareType(e.target.value as typeof shareType)} aria-describedby={described("share")}>
          {defaults.share_types.map((share) => (
            <option key={share} value={share}>
              {SHARE_WORDS[share] ?? share}
            </option>
          ))}
        </select>
      </div>
      {advanced && (
        <>
          <h4>Advanced settings</h4>
          <div className="field-row">
            <div className="field has-tip">
              <LabelTip id="min-size" htmlFor="min-size" label="Smallest side, px" tip={TIPS.minSize} />
              <input id="min-size" type="number" min={1} value={minSize} onChange={(e) => setMinSize(e.target.value)} placeholder={String(defaults.min_size)} aria-describedby={tipId("min-size")} />
            </div>
            <div className="field has-tip">
              <LabelTip id="seed" htmlFor="seed" label="Seed" tip={TIPS.seed} />
              <input id="seed" type="number" value={seed} onChange={(e) => setSeed(e.target.value)} placeholder="random, kept in the Manifest" aria-describedby={tipId("seed")} />
            </div>
          </div>
          <div className="field-row">
            <div className="field has-tip">
              <LabelTip id="frame-gap" htmlFor="frame-gap" label="Seconds between frames of a video" tip={imagesOnly ? IMAGES_ONLY : TIPS.frameGap} />
              <input id="frame-gap" type="number" min={0.001} step="any" value={frameGap} disabled={imagesOnly} onChange={(e) => setFrameGap(e.target.value)} placeholder={String(defaults.frame_gap)} aria-describedby={tipId("frame-gap")} />
            </div>
            <div className="field has-tip">
              <LabelTip id="max-frames" htmlFor="max-frames" label="Frames per video, at most" tip={imagesOnly ? IMAGES_ONLY : TIPS.maxFrames} />
              <input id="max-frames" type="number" min={1} value={maxFrames} disabled={imagesOnly} onChange={(e) => setMaxFrames(e.target.value)} placeholder={String(defaults.max_frames_per_video)} aria-describedby={tipId("max-frames")} />
            </div>
          </div>
          <div className="field has-tip">
            <LabelTip
              id="blur"
              label={
                <label className="check">
                  <input type="checkbox" checked={blurOn} onChange={(e) => setBlurOn(e.target.checked)} aria-describedby={tipId("blur")} /> Skip blurry pictures
                </label>
              }
              tip={TIPS.blur}
            />
            {blurOn && (
              <input
                aria-label="Blur threshold; higher is stricter"
                type="number"
                min={0}
                step="any"
                value={blur}
                onChange={(e) => setBlur(e.target.value)}
                placeholder={`threshold ${defaults.blur_threshold}; higher is stricter`}
              />
            )}
          </div>
          <div className="field has-tip">
            <LabelTip id="ignore" htmlFor="ignore" label="Never pick these files" tip={TIPS.ignore} />
            <input id="ignore" type="text" value={ignore} onChange={(e) => setIgnore(e.target.value)} placeholder="none; e.g. IMG_*, car.png" aria-describedby={tipId("ignore")} />
          </div>
          <div className="field has-tip">
            <LabelTip id="ignore-folder" htmlFor="ignore-folder" label="Skip folders named" tip={TIPS.ignoreFolder} />
            <input id="ignore-folder" type="text" value={ignoreFolder} onChange={(e) => setIgnoreFolder(e.target.value)} placeholder="none; e.g. screens*, tmp" aria-describedby={tipId("ignore-folder")} />
          </div>
        </>
      )}
      {problem && <p className="hint is-problem" role="alert">{problem}</p>}
      <div className="button-row">
        <button type="submit" className="primary" disabled={sending || busy !== null} title={busy ?? undefined}>
          Add to Pool
        </button>
        {!advanced && (
          <button type="button" onClick={props.onAdvanced}>
            Advanced settings
          </button>
        )}
      </div>
      <CommandStatus id={commandId} running="Adding pictures…" done="Added." onEnd={props.onStarted} />
    </form>
  );
}

const SHARE_WORDS: Record<string, string> = {
  equal: "equally per folder",
  square: "by the square root of each folder's size",
  random: "not at all: all pictures together",
};
