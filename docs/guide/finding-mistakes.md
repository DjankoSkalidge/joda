[Docs](../README.md) › Finding mistakes

# Finding mistakes

Scores tell you *how good* a model is. Inspecting shows you *where it goes wrong*, and so what to
annotate or fix next.

## Start an Inspection

Click **Inspect**, the glasses above the hexagons, or **Inspect** in a run's fold-out in the Models
panel.

![The Inspect dialog](../images/dialog-inspect.webp)

- **Model**: which run's model to look through.
- **Images**:
  - **Test reserve**: the pictures every run is scored on, with your Boxes as they are now. The
    honest view: the model never trained on these.
  - **Pool**: every picture in the Pool, including the ones the model trained on.
  - **Folder**: any folder of pictures, such as new photos the model has never seen.
- **Only Mistakes**: skip straight to the pictures where the model gets it wrong.

## Look through the pictures

![Inspecting a model](../images/inspection.webp)

The model's Boxes are drawn with their Label and how sure the model is (*ball 0.95*). Pictures in
the Test reserve carry a **TEST RESERVE** badge.

- **← / →**: previous and next picture.
- **Threshold**: drag the slider, or press **+** and **−**, to change how sure the model must be.
  Boxes below it disappear as you drag, so you can see what a stricter or looser model would find.
  It starts at the run's best threshold.
- **Show Ground Truth (B)**: also draws your own Boxes, dashed, to compare with the model's.
- Hold **Space** to hide the model's Boxes for a moment.

## Only the mistakes

**Only Mistakes (W)** jumps from one mistake to the next. A mistake is a Box you drew that the
model missed, or a Box the model drew where there is nothing. The status line says how many of
each, such as *1 missed · 1 extra*.

![A mistake: the paddle is found, but its Box is far too big](../images/inspection-mistakes.webp)

Here the model found the paddle, but drew its Box far too big, so it counts as one missed paddle
(your dashed Box) and one extra (the model's). A run trained longer or on more pictures does
better.

Look at mistakes on the **Test reserve** first, and look for patterns: the same kind of picture
missed again and again (dark ones, far-away objects, an unusual angle) is what to add more of.

## Mark pictures to fix

Sometimes the model is right and *your* Box is wrong: loose, missing, or with the wrong Label.
Press **M** to mark such a picture. When you close the Inspection, the Dashboard lists the marked
pictures, and **Re-annotate the marked images** opens just those to fix.

Fixing Boxes in the Test reserve makes the scores more trustworthy. But looking at the same test
pictures again and again also wears them out; see
[Keeping the tests fair](keeping-tests-fair.md).

## Small things

**Tiles (T)** also runs the model on enlarged parts of the picture, which helps it find small or
far-away objects. Boxes found this way are marked. It is slower, and it is a help for finding
things to annotate, not a score of the model.

## Leaving and coming back

**Close** (or Esc) ends the Inspection. If you leave the page without closing it, the Dashboard
offers to **Resume** where you were.
