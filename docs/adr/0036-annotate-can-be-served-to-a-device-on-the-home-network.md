# Annotate can be served to a device on the home network

Annotating is the slowest part of the cycle, and a desk is not always the best place for it. A tablet with a pen, or a phone on the sofa, is often nicer. So `joda annotate --remote` serves the annotate session as a web page to one device on the same network, instead of opening the Tkinter window. The window stays the default.

This partly revisits ADR 0001. It turned down a local web UI because of "a server, a frontend, and a second language to maintain". The Dashboard (ADR 0012) has brought all three since, so the page is a second entry of the same front end, and its server is FastAPI like the Dashboard's.

## The same session, another UI

`_annotate` already took its UI as a parameter, and `AnnotationSession` holds every behaviour. `--remote` swaps the window for a server around that session. The lock on the Pool (ADR 0014), the queue, the Test reserve decisions (ADR 0008), the orientation baking (ADR 0003), `--only-labels` with its locked Boxes (ADR 0034) and the Project log line (ADR 0016) are all unchanged. The session only gains `set_boxes`, which checks Boxes edited elsewhere, and `path_at`.

The page edits the current image's Boxes itself and sends them with Save & Next. Every stroke stays on the device, and a Wi-Fi hiccup cannot lose half a Box. Each change names the queue position the page is at, and the server refuses another one (409), so a double-tapped Save never saves into the next image. Images are sent upright, as JPEGs at most 2560 pixels on their longest side. Boxes are relative to the image, so the size does not matter to them.

## Who it answers

It listens on the network, so it trusts less than the Dashboard, and it can do less:

- **One address, not all.** By default it uses this computer's address on the network its default route uses. `--host` names another one. Public addresses and 0.0.0.0 are refused; private, loopback and 100.64/10 (VPNs such as Tailscale) are accepted.
- **Only the printed link signs in.** A token in the link, and in the QR code, is swapped for a SameSite=Strict cookie, as in the Dashboard. The token is new for each session.
- **Host and Origin are checked as in the Dashboard.** A change must be JSON (or empty) with `X-Joda: 1` from the page's own origin.
- **One device at a time.** Signing in, or "Use it here", gives the session to that device, and the one before gets 423. Two tabs can never both save into one queue.
- **Only what the window does**, on the session's own queue. Images are asked for by their position, never by name or path.
- **Plain HTTP.** HTTPS on a home network would mean a self-signed certificate that every device has to trust by hand. Anyone who can read the Wi-Fi's traffic can see the link and the images, and the help text says so. Browsers keep some features (the screen wake lock) for HTTPS, so the page does without them.

The Dashboard itself stays on 127.0.0.1. Opening it to the network would expose training, deleting runs, uploads and the folder dialog, for no gain to annotating.

## Gestures

Swipes are made for flicking through a queue: left is Save & Next, right is Back, up is Skip, down is Discard. A one-finger drag therefore cannot also draw a Box. A pen and a mouse draw at once, and a finger draws after holding still for 350 ms, with a ring that shows the wait. A swipe shows what it will do while the finger moves, and only acts when the finger is lifted far enough along. Discard needs no confirmation, but its toast offers Back. While zoomed in, one finger pans instead of swiping.

## The Dashboard

The ▾ beside Annotate chooses *this computer* or *a phone or tablet*; the choice is kept in the browser. A remote session needs no display, so it can start when `joda serve` has none. The command prints its link on a line of its own, and the command's detail shows that link as a QR code (`link`, `link_qr`). `POST /api/commands/{id}/stop` sends it SIGINT, as Ctrl+C does, for when the device is out of reach. A request with no body needs only `X-Joda: 1`, as a DELETE does (ADR 0020).

## Considered options

- **Remote desktop to the Tk window:** no code to write, but the iPad acts as a mouse on a desktop-sized window, with lag on every stroke.
- **Opening the Dashboard to the network:** one server instead of two, but far more is exposed than annotating needs.
- **The server saving each Box as it is drawn:** the page would always be in sync, but every stroke would wait on the Wi-Fi, and a half-done image would no longer be "nothing saved until Save & Next" as in the window.
