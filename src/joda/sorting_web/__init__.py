"""`joda sort-boxes --remote`: Sort Boxes on a phone, tablet or another computer (ADR 0050).

The web side of Sort Boxes, as joda.annotate_web is of annotate. The SortSession (joda.sorting)
runs here, and a small server shows it to one device at a time, on the home network only, with
what joda.device shares. Its models are also what `joda serve` answers with when it holds a
session itself (joda.dashboard.sorting), so the page's view is one component for both. The page
is the front end's third entry (frontend/sort_boxes.html), built into the Dashboard's static folder.
"""
