# Annotate can start an image with a run's Suggestions

Drawing every Box by hand is slow once a Training run already finds most of them. A run's model can draw them first, so annotating becomes deleting the wrong ones and drawing the missing ones.

- **`jdas annotate POOL --suggest-from MODEL`** names a Training run's ONNX export (`weights/best.onnx`). Each image starts with its Suggestions: the model's Predictions, drawn as editable Boxes, dotted and tagged `?` in the window and marked `suggested` for the annotate page. Deleting one rejects it; drawing adds what it missed.
- **Save & Next keeps the Suggestions not deleted**, as they are. They are then Boxes like any other, Ground Truth for the runs that follow. Unsaved Suggestions are unsaved changes: Previous and closing ask first.
- **Each Label at its own Confidence threshold**, the one where its F1 on val was best (ADR 0033), from the newest test that chose one. A Label without one is suggested at the run's shared threshold (ADR 0022), and annotate says so. A model of no tested run has neither and is refused, before the Pool changes, with `jdas test` as the way out.
- **Only Labels the image is still to be checked for.** An Unannotated image is suggested every Label the session checks; an Incomplete one only those it lacks; an image already checked for them none. So Previous and `--redo` never bring back a Suggestion deleted before. With `--only-labels`, only those Labels; Labels the run did not train on get none, and annotate names them. A Suggestion overlapping a saved Box of its Label (IoU 0.5) is left out.
- **The Project log** records the run (`run`), and how many Suggestions were on the images saved (`suggested`) and how many of them were saved as they were (`kept`).
- **On the Dashboard**, the Annotate dialog can choose a run with an ONNX model to suggest from (`suggest_from`); a run without one is refused.

## Considered Options

- **Accept each Suggestion by hand**, saving only those: no model Box would ever be saved unseen, but most Suggestions of a good run are right, and accepting them one by one is the work Suggestions are meant to save.
- **A threshold slider in the annotate window**: more control, but one more thing to set per session, and the run's tests already chose each Label's threshold where its F1 is best.
- **Suggest on every image, checked or not**: a `--redo` would show the model's view next to the saved Boxes, but a Suggestion deleted before would come back and be saved by Save & Next.

## Consequences

- An image saved with Suggestions left as they are has the model's Boxes as its Ground Truth. Its Test reserve is decided by them at its first save, as for any Box (ADR 0008). `kept` against `suggested` in the Project log shows how much was taken as suggested.
- Runs trained on Suggestions kept unchecked learn their teacher's mistakes; the person at Save & Next is the only check.
- A Prediction runs when an image is shown, so each image waits for the model; on a CPU it can be felt.
