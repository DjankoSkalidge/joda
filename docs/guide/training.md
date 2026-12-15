[Docs](../README.md) › Training

# Training

A Training run teaches a model from your annotated pictures, then scores it on pictures it never
saw. Each run is kept with its settings and scores, so you can try things and compare.

## Start a run

Click **Train** on the Dashboard, or **+ New Training run** in the Models panel.

![The New Training run dialog](../images/dialog-train.webp)

- **Model family**: **YOLO** is fast and a good first choice. **RT-DETR** and **RF-DETR** are
  transformer models: slower to train, sometimes better on hard pictures.
- **Model**: the size. Larger models find more but train and run slower. Start with the default.
- **Why this run**: a short note, such as *fixed loose Boxes* or *more night pictures*. It is shown
  next to the run, and in a few weeks you will be glad you wrote it.

Then **Start training**, or **Add to queue** (see [below](#the-train-queue)).

The first run takes longer: joda downloads the training tool and the model's pretrained weights
once.

### Advanced

Under **Advanced** you can train on some Labels only, use fewer pictures for a quick test, and
change the training settings, such as how many rounds (*epochs*) to train. The defaults are good;
the **?** next to each setting explains it, and so does the Terminology tab.

If your Labels have [Attributes](sorting-boxes.md), Advanced also has **Classes**, where a Label can
train as one class per Choice, such as `ball_white` and `ball_orange`.

## Follow a run

The Models panel shows the run while it trains: how far it is, and a chart of how well it does
after each round.

![A run training](../images/models-running.webp)

The line should climb and then level off. Training stops on its own when it stops improving.

- **Stop and test**: stop now, then score and export the best model so far.
- **Stop without testing**: stop now and keep the weights, but skip the scores.

A run keeps training when you close the browser. It even keeps going if you stop `joda serve`.

## Read the scores

When a run finishes, its row shows its main score, and its fold-out the details:

![A finished run](../images/models-panel.webp)

The scores come from the **Test reserve**: pictures set aside from the start that no model trains
on (see [Keeping the tests fair](keeping-tests-fair.md)). In short:

| Score | Means | Higher is |
|---|---|---|
| **Precision** | Of the Boxes the model found, how many were right | fewer false alarms |
| **Recall** | Of the things that were there, how many the model found | fewer misses |
| **F1** | Precision and recall in one number | better balance |
| **mAP50-95** | The overall score, also counting how tight the Boxes are. The number shown next to each run | better |

Precision, recall and F1 depend on the **Confidence threshold**: how sure the model must be before
a Box counts. joda picks the threshold where F1 is best, and each Label also gets a threshold of
its own (**Own threshold**).

Scores of 1.000, as in these screenshots, mean the test was too easy. That happens with the drawn
Example pictures, but rarely with real photos.

## Compare runs

**Compare runs**, at the bottom of the Models panel, puts two to six runs side by side. The best
value in each row is marked ▲.

![Comparing three runs](../images/compare.webp)

## The Train queue

**Add to queue** in the New Training run dialog lines a run up instead of starting it. The queue
starts each run when the one before it has finished, so you can set up a few runs before leaving
for the night.

![The Train queue](../images/models-queue.webp)

The queue is shown at the top of the Models panel. **↑** and **↓** change the order, **✕** removes a
run, and **Pause** and **Resume** stop and restart it. Queued runs only start while `joda serve` is
running. When it stops, a run that is already training goes on, and the ones that wait are kept: they
are back when you start `joda serve` again, paused until you click **Resume**.

## Export a model

A run exports its model as an ONNX file, which other programs can run. **Export** on the Dashboard
makes a smaller copy of it, at half the size, and scores the copy so you can see what that cost:
usually nothing.

![The Export dialog](../images/dialog-export.webp)

The copy is listed in the run's fold-out.

## Delete a run

**Delete run** in a run's fold-out deletes its folder for good. It asks first.
