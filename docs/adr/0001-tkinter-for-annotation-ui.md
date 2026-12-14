# Tkinter + Pillow for the annotation UI

The annotation tool's UI is a single image canvas with a handful of buttons, so we use Tkinter (stdlib) with Pillow for image loading rather than PySide6/Qt or a local web UI. Keeping `pip install joda` lightweight matters more for a utility package than a polished look.

## Considered Options

- **PySide6/Qt**: better HiDPI and image handling, but a ~100 MB dependency.
- **Local web UI** (server + browser): most flexible and remote-capable, but adds a server, a frontend, and a second language to maintain.
