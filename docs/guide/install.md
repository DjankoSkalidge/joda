[Docs](../README.md) › Install and start

# Install and start

You type three commands once: one to install joda, one to start a Project, and one to open it in
the browser. Everything after that happens on the Dashboard.

## What you need

- **Linux or macOS.**
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)**, which installs joda and the
  training tools for you.
- **Node.js 20.19 or newer**, once, to build the Dashboard.
- **An NVIDIA graphics card** to train in reasonable time. Without one, joda trains on the
  processor, which is much slower.
- **ffmpeg** (optional) to take pictures from videos. Without it, videos are skipped.

## 1. Install joda

```bash
git clone https://github.com/DjankoSkalidge/joda.git
cd joda
./install.sh --extra inspect --extra quantize --extra dashboard
(cd frontend && npm ci && npm run build)
```

This puts the `joda` command in `~/.local/bin` and builds the Dashboard's page.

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
cd joda
git pull
./install.sh --extra inspect --extra quantize --extra dashboard
(cd frontend && npm ci && npm run build)
```
