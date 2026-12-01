"""`jdas split-label --remote`: sort a Label split's Boxes on a phone, tablet or another computer (ADR 0046).

The web side of a Label split, as jdas.annotate_web is of annotate. The SplitSession
(jdas.label_split) runs here, and a small server shows it to one device at a time, on the home
network only, with what jdas.device shares. Its models are also what `jdas serve` answers with
when it holds a session itself (jdas.dashboard.label_splitting), so the page's view is one component
for both. The page is the front end's third entry (frontend/label_split.html), built into the
Dashboard's static folder.
"""
