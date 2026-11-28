# Annotate opens a dialog on the Dashboard

Annotate on the Dashboard started a session at once, and a ▾ beside it held its choices: the Labels to check (ADR 0034) and whether to annotate on a phone or tablet (ADR 0036). The choices were easy to miss, and the button had to name them on a second row so a session was not started with Labels left unticked from before. Train already opens a dialog with its choices, so Annotate now does too.

- **The Annotate button opens a dialog**, as Train does. It is disabled while annotate is open or the Pool is open in another command, as before.
- **Annotate on a phone or tablet** is a switch, kept in the browser as the ▾'s choice was. When `jdas serve` has no display it is on and cannot be switched off, with the reason under it, instead of Annotate being disabled.
- **Check the images for** lists the Labels with a checkbox each, all ticked to start with, when there is more than one. All ticked is an ordinary session; some, `--only-labels` those; none, and Start annotating is disabled. The choice lasts until the page is loaded again.
- **Start annotating** starts the session, and a refusal shows in the dialog. The QR code or the status shows under the hexagons as before.
- The ▾ and the button's second row are gone. The Annotate Nudge always shows under the button, since it no longer knows which Labels the next session checks.

This replaces the Dashboard parts of ADR 0034 and ADR 0036; the commands are unchanged.
