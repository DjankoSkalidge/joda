import { useState } from "react";
import { api, started, type AddToPoolRequest, type Config, type PoolSummary } from "../api/client";
import { floatOrNull, formatPercent, intOrNull, listOf, usableImages } from "../numbers";
import { CommandStatus } from "./CommandStatus";
import { FolderField } from "./FolderField";
import { UploadZone, useUploadToPool } from "./UploadDrop";

/** Pool details, and the form that adds pictures to it (every add-to-pool option, defaults shown).

One photo or video dropped anywhere on the panel is added as it is (ADR 0019). */
export function PoolPanel(props: { pool?: PoolSummary; config?: Config; onStarted: () => void }) {
  const { pool, config, onStarted } = props;
  const upload = useUploadToPool(pool, onStarted);
  return (
    <div className={`panel-columns${upload.hovering ? " is-drop-target" : ""}`} {...upload.dropHandlers}>
      <section>
        <h3>Pool details</h3>
        {pool ? <PoolDetails pool={pool} /> : <p className="muted">…</p>}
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

function AddForm(props: { config: Config; pool?: PoolSummary; onStarted: () => void }) {
  const defaults = props.config.add_to_pool;
  const windowsReason = props.config.windows.reason ?? null;
  const [source, setSource] = useState("");
  const [count, setCount] = useState("");
  const [types, setTypes] = useState(defaults.default_types);
  const [shareType, setShareType] = useState(defaults.default_share_type);
  const [seed, setSeed] = useState("");
  const [minSize, setMinSize] = useState("");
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
