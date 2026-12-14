"""`joda annotate --remote`: annotate on a phone, tablet or another computer on this network (ADR 0036).

The web side of annotate, as joda.sorting_web is of Sort Boxes. The AnnotationSession
(joda.annotation) runs here, as with the window, and a small web server shows it to one device
at a time, on the home network only, with what joda.device shares. Its models are also what
`joda serve` answers with when it holds a session itself (joda.dashboard.annotating), so the
page's view is one component for both. The page is the front end's second entry
(frontend/annotate.html), built into the Dashboard's static folder.
"""
