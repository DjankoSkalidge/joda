[Docs](../README.md) › Install and start

# Install and start

You type three commands once: one to install joda, one to start a Project, and one to open it in
the browser. Everything after that happens on the Dashboard.

## What you need

- **Linux, or a Mac with an Apple processor** (M1 or newer, macOS 14 or newer). joda does not
  install on Intel Macs.
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)**, which installs joda and the
  training tools for you.
- **An NVIDIA graphics card** to train in reasonable time. Without one, joda trains on the
  processor, which is much slower.
- **ffmpeg** (optional) to take pictures from videos. Without it, videos are skipped.

## 1. Install joda

```bash
uv tool install --python 3.14 joda
```

This puts the `joda` command in `~/.local/bin`. If uv says that folder is not on your `PATH`, run
`uv tool update-shell` and open a new terminal. joda runs on Python 3.12 to 3.14; uv downloads one
if you have none.

If joda later says `No module named 'tkinter'`, your system's Python lacks its windows. Install joda
on one of uv's own Pythons instead:

```bash
uv tool install --reinstall --managed-python --python 3.14 joda
```

To change joda itself, [install it from a clone](../development.md#install-from-a-clone).

## 2. Start a Project

A Project is one folder for one model you want to make: your pictures, the Boxes you draw on them,
and every model you train. Start it with the names of the things the model should find, its
**Labels**:

```bash
joda init ~/projects/birds --labels pigeon,sparrow
```

Labels can be added later on the Dashboard.

**Just trying joda out?** Start from an Example instead: a Project with 300 drawn pictures, most of
them annotated already, so you can train a model within minutes:

```bash
joda init ~/projects/table_tennis --example ping_pong
```

There are three Examples: `ping_pong` (balls and paddles), `pizza_hotdog` and `cars_bikes`. The
screenshots in this guide come from `ping_pong`.

**Have a dataset annotated elsewhere** (YOLO or COCO)? Start from it:

```bash
joda init ~/projects/birds --from ~/datasets/birds-yolo
```

## 3. Open the Dashboard

```bash
joda serve ~/projects/birds
```

Your browser opens on the Dashboard. Leave the command running while you work: it is what the
Dashboard talks to. Stop it with `Ctrl+C` when you are done; next time, run `joda serve` again.

The Dashboard is only reachable from this computer. The link it opens signs you in; to use another
browser, open the link that `joda serve` prints there.

Next: [The Dashboard](the-dashboard.md).

## Updating joda

```bash
uv tool upgrade joda
```

What changed is in the [changelog](../../CHANGELOG.md).
