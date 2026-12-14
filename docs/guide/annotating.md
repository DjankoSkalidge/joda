[Docs](../README.md) › Annotating

# Annotating

Annotating means drawing a Box around every thing in a picture that the model should learn to
find, and giving each Box its Label. It is the slowest part of making a model, and the part that
decides how good it gets.

## Start

Click **Annotate** on the Dashboard.

![The Annotate dialog](../images/dialog-annotate.webp)

- **Annotate on a phone or tablet**: off, the pictures open right here, over the Dashboard. On, see
  [below](#on-a-phone-or-tablet).
- **Check the images for**: normally every Label. Untick some to go through the pictures for one
  Label only, for example after adding a Label. Boxes of the unticked Labels stay as they are.
- **Suggest Boxes from**: once you have trained a model, choose one of its runs here, and every
  picture starts with the Boxes that model finds. See [Suggestions](#suggestions).

Then **Start annotating**. The first time, a card explains the controls:

![How it works](../images/annotate-help.webp)

## Drawing Boxes

![Annotating a picture](../images/annotate-view.webp)

- **Drag** to draw a Box with the selected Label. The Label buttons at the top, or the keys
  **1**–**9**, choose the Label.
- **Click** a Box to select it: drag its middle to move it, a corner to resize it, or click a Label
  to change its Label. **Right-click** a Box, or press **Delete**, to delete it. **Ctrl+Z** undoes.
- **Ctrl + scroll**, or **+** and **−**, zoom in; **0** shows the whole picture again.

When the picture is done:

| Button | Key | What it does |
|---|---|---|
| **Save & Next** | Enter | Saves the Boxes and shows the next picture. A picture saved without Boxes is a Background image |
| **Skip** | S | Leaves the picture for later; it comes back next time |
| **Discard** | D | Keeps the picture out of every model for good, for pictures that are broken or do not belong |
| **Back** | ← | Goes back to the picture before, to change it and save again |

Nothing is saved until **Save & Next**. **Close** ends the session; you can stop at any time and
carry on later.

**Tips for good Boxes:** draw them tight around the thing, include things that are partly hidden
or cut off by the edge, and be consistent: if a half-visible ball counts once, it counts every
time.

## Suggestions

Once a model is trained, it can do the first draft. Choose its run in **Suggest Boxes from**, and
each picture opens with the model's Boxes, dotted and marked **?**. Delete the wrong ones, fix the
loose ones, draw the missing ones, and **Save & Next** keeps the rest. Annotating this way is much
faster, and it shows you where the model still struggles.

## Adding a Label

Want the model to find something new? Open the **Annotations** panel and click **+ Add Label**.
Type its name and choose **Add and annotate**.

![The Annotations panel](../images/annotations-panel.webp)

The panel also shows how far each Label is annotated, how many Boxes it has, and how big they are.

Every picture annotated before now has to be looked at again for the new Label, so the Dashboard
counts it as *Incomplete* until you have. Annotate opens on those pictures with their Boxes shown
and the new Label selected, so you only add the new Label's Boxes and press **Save & Next**.
Training leaves Incomplete pictures out until they are checked.

## On a phone or tablet

Annotating on a tablet with a pen, or on the sofa with a phone, is often more comfortable. Switch
on **Annotate on a phone or tablet** in the Annotate dialog, and a QR code appears on the
Dashboard. Scan it with the device's camera; it must be on the same Wi-Fi as this computer.

On a touch screen:

- **Draw** with the pen, or hold a finger still for a moment and then drag.
- **Swipe** left for Save & Next, right for Back, up for Skip, down for Discard.
- **Tap** a Box to select it; **pinch** to zoom.

Only one device can annotate at a time. **Finish** on the device, or **Stop** on the Dashboard,
ends the session. The connection is not encrypted, so only use this on your own network.

## Fixing pictures

Pictures marked while [finding mistakes](finding-mistakes.md) are listed on the Dashboard when you
close the Inspection. **Re-annotate the marked images** opens just those.
