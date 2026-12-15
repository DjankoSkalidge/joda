# Docs screenshots

Takes every screenshot in [`docs/images/`](../../docs/images/) again, with headless Chrome, on the
`ping_pong` Example Project. Run it after a change to the Dashboard, or to show another theme:

```bash
tools/docs-screenshots/run.sh            # the Dashboard's own look
tools/docs-screenshots/run.sh joda       # a theme from frontend/src/themes
```

It makes the Project in a temporary folder and trains three short runs on it (a few minutes on a
GPU), so the scores and charts are real. Then `shoot.mjs` starts `joda serve` on the Project and
runs each scene in `scenes.mjs`: one screen of the Dashboard, set up by clicking through it. The
Project's folder is shown as `/home/you/projects/table_tennis`.

Needs `joda` on the PATH (or `JODA=…`), Node.js, and Google Chrome or Chromium (`CHROME=…`, default
`/usr/bin/google-chrome`).

To shoot only some scenes on a Project you already have:

```bash
cd tools/docs-screenshots && npm install
node shoot.mjs ~/projects/table_tennis /tmp/shots dashboard inspection
```
