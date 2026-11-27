"""`jdas annotate --remote`: annotate on a phone, tablet or another computer on this network (ADR 0036).

The annotate session runs here, as with the window; a small web server shows it to one
device at a time, on the home network only. The page is the front end's second entry
(frontend/annotate.html), built into the Dashboard's static folder.
"""

# What `jdas annotate --remote` prints before its link, so the Dashboard can find it in its output.
LINK_PREFIX = "Open on your device: "
