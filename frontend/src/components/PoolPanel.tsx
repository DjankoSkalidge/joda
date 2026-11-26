import { useState } from "react";
import { api, started, type AddToPoolRequest, type Config, type PoolSummary } from "../api/client";
import { floatOrNull, formatPercent, intOrNull, listOf, usableImages } from "../numbers";
import { ancestors, isLeftOut } from "../sourceFolders";
import { CommandStatus } from "./CommandStatus";
import { FolderField } from "./FolderField";
import { UploadZone, useUploadToPool } from "./UploadDrop";

/** Pool details, and the form that adds pictures to it (every add-to-pool option, defaults shown).

One photo or video dropped anywhere on the panel is added as it is (ADR 0019). */
export function PoolPanel(props: {
  pool?: PoolSummary;
  config?: Config;
  onStarted: () => void;
  switchedOff: string[];
  changed: boolean; // the switches differ from the newest run's choice (a draft kept in this browser)
  onSwitch: (off: string[]) => void;
  onReset: () => void;
}) {
  const { pool, config, onStarted } = props;
  const upload = useUploadToPool(pool, onStarted);
  return (
    <div className={`panel-columns${upload.hovering ? " is-drop-target" : ""}`} {...upload.dropHandlers}>
      <section>
        <h3>Pool details</h3>
        {pool ? <PoolDetails pool={pool} /> : <p className="muted">…</p>}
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
        <h3>Add to Pool</h3>
        <UploadZone upload={upload} />
        {config ? <AddForm config={config} pool={pool} onStarted={onStarted} /> : <p className="muted">…</p>}
      </section>
    </div>
  );
}

function PoolDetails({ pool }: { pool: PoolSummary }) {
  const { images, test_reserve: reserve } = pool;
  const rows: [string, number, string?][] = [
    ["Images", images.total],
    ["Annotated, with Boxes", images.annotated],
    ["Negative samples", images.negative, "annotated with zero Boxes"],
    ["Incomplete", images.incomplete, "not checked for every Label yet"],
    ["Unannotated", images.unannotated],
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
            <span className="muted"> ({reserve.reserved_with_boxes} with Boxes, {reserve.reserved_negatives} Negative)</span>
          </dd>
        </div>
        <div>
          <dt>Settings</dt>
          <dd>
            {formatPercent(reserve.fraction)} of images with Boxes, {formatPercent(reserve.negative_ratio)} Negative
          </dd>
        </div>
        {reserve.undecided > 0 && (
          <div>
            <dt>Not decided yet</dt>
            <dd>{reserve.undecided} (annotate decides them)</dd>
          </div>
        )}
      </dl>
      {pool.missing > 0 && (
        <p className="notice">
          {pool.missing} image{pool.missing === 1 ? " is" : "s are"} recorded but no longer in the folder.
        </p>
      )}
      <p className="muted small">{usableImages(pool).toLocaleString()} usable images.</p>
    </>
  );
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

function AddForm(props: { config: Config; pool?: PoolSummary; onStarted: () => void }) {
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

  const busy = props.pool?.open_in ? "The Pool is open in another command" : null;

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
      frame_gap: types === "images" ? null : floatOrNull(frameGap),
      max_frames_per_video: types === "images" ? null : intOrNull(maxFrames),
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

  return (
    <form className="form" onSubmit={submit}>
      <FolderField
        id="source"
        label="Source folder: the photos and videos to pick from"
        value={source}
        onChange={setSource}
        dialogTitle="Choose the folder to pick pictures from"
        windowsReason={windowsReason}
        required
      />
      <div className="field-row">
        <div className="field">
          <label htmlFor="count">How many pictures</label>
          <input id="count" type="number" min={1} required value={count} onChange={(e) => setCount(e.target.value)} placeholder="e.g. 200" />
        </div>
        <div className="field">
          <label htmlFor="types">Pick from</label>
          <select id="types" value={types} onChange={(e) => setTypes(e.target.value as typeof types)}>
            {defaults.types.map((type) => (
              <option key={type} value={type}>
                {type === "both" ? "images and video frames" : type === "videos" ? "video frames" : "images"}
              </option>
            ))}
          </select>
        </div>
      </div>
      <div className="field">
        <label htmlFor="share">Divide the picks among folders</label>
        <select id="share" value={shareType} onChange={(e) => setShareType(e.target.value as typeof shareType)}>
          {defaults.share_types.map((share) => (
            <option key={share} value={share}>
              {SHARE_WORDS[share] ?? share}
            </option>
          ))}
        </select>
      </div>
      <div className="field-row">
        <div className="field">
          <label htmlFor="min-size">Smallest side, px</label>
          <input id="min-size" type="number" min={1} value={minSize} onChange={(e) => setMinSize(e.target.value)} placeholder={String(defaults.min_size)} />
        </div>
        <div className="field">
          <label htmlFor="seed">Seed</label>
          <input id="seed" type="number" value={seed} onChange={(e) => setSeed(e.target.value)} placeholder="random, kept in the Manifest" />
        </div>
      </div>
      {types !== "images" && (
        <div className="field-row">
          <div className="field">
            <label htmlFor="frame-gap">Seconds between frames of a video</label>
            <input id="frame-gap" type="number" min={0.001} step="any" value={frameGap} onChange={(e) => setFrameGap(e.target.value)} placeholder={String(defaults.frame_gap)} />
          </div>
          <div className="field">
            <label htmlFor="max-frames">Frames per video, at most</label>
            <input id="max-frames" type="number" min={1} value={maxFrames} onChange={(e) => setMaxFrames(e.target.value)} placeholder={String(defaults.max_frames_per_video)} />
          </div>
        </div>
      )}
      <div className="field">
        <label className="check">
          <input type="checkbox" checked={blurOn} onChange={(e) => setBlurOn(e.target.checked)} /> Skip blurry pictures
        </label>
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
      <div className="field">
        <label htmlFor="ignore">Never pick these files</label>
        <input id="ignore" type="text" value={ignore} onChange={(e) => setIgnore(e.target.value)} placeholder="none; e.g. IMG_*, car.png" />
      </div>
      <div className="field">
        <label htmlFor="ignore-folder">Skip folders named</label>
        <input id="ignore-folder" type="text" value={ignoreFolder} onChange={(e) => setIgnoreFolder(e.target.value)} placeholder="none; e.g. screens*, tmp" />
      </div>
      {problem && <p className="hint is-problem" role="alert">{problem}</p>}
      <button type="submit" className="primary" disabled={sending || busy !== null} title={busy ?? undefined}>
        Add to Pool
      </button>
      <CommandStatus id={commandId} running="Adding pictures…" done="Added." onEnd={props.onStarted} />
    </form>
  );
}

const SHARE_WORDS: Record<string, string> = {
  equal: "equally per folder",
  square: "by the square root of each folder's size",
  random: "not at all: all pictures together",
};
