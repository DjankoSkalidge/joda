"""`jdas annotate --remote`: annotate on a phone, tablet or another computer on this network (ADR 0036).

The web side of annotate, as jdas.label_split_web is of a Label split. The AnnotationSession
(jdas.annotation) runs here, as with the window, and a small web server shows it to one device
at a time, on the home network only, with what jdas.device shares. Its models are also what
`jdas serve` answers with when it holds a session itself (jdas.dashboard.annotating), so the
page's view is one component for both. The page is the front end's second entry
(frontend/annotate.html), built into the Dashboard's static folder.
"""
