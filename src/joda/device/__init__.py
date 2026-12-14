"""What the device servers share: `joda annotate --remote` and `joda sort-boxes --remote` (ADR 0036, ADR 0047).

`app` is the core of their web apps: the Host and Origin checks, signing in with the printed
token, one device at a time, and the page. `serve` chooses the address and port, prints the link
and QR code, and runs the app until Finish or Ctrl+C. joda.annotate_web and joda.sorting_web each
add only their own session's routes, and depend on this package, never on each other.
"""
