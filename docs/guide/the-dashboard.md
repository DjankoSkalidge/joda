[Docs](../README.md) › The Dashboard

# The Dashboard

![The Dashboard](../images/dashboard.webp)

The Dashboard shows your Project as three hexagons, in the order the work goes:

| Hexagon | What it holds |
|---|---|
| **Pool** | Your pictures: how many there are, and how many still need annotating |
| **Annotations** | The Boxes you drew: how much of the Pool is annotated, per Label |
| **Models** | Your Training runs: each one a model trained on the annotations, with its scores |

The buttons on the arrows between them are the steps:

- **Add to Pool** brings pictures in. → [Adding pictures](adding-pictures.md)
- **Annotate** opens the pictures to draw Boxes on. → [Annotating](annotating.md)
- **Train** trains a model. → [Training](training.md)
- **Export** makes a smaller copy of a model. → [Training](training.md#export-a-model)
- **Inspect**, the glasses above, shows what a model sees. → [Finding mistakes](finding-mistakes.md)
- **Sort Boxes** appears once your Labels have Attributes. → [Sorting Boxes](sorting-boxes.md)

The small notes under a button suggest what to do next, such as *Only 60 images left to annotate*.
The step that most needs doing is highlighted.

## The panels

Click a hexagon to open its panel. The arrow tab on the panel's edge pulls it out over the whole
screen, and back.

![The Pool panel](../images/pool-panel.webp)

- **Pool**: the pictures by status (annotated, Background, Incomplete, Unannotated, Discarded), the
  Test reserve (see [Keeping the tests fair](keeping-tests-fair.md)), and the folders your pictures
  came from.
- **Annotations**: how far each Label is annotated, the number of Boxes and their sizes, and the
  buttons to add a Label or an Attribute.
- **Models**: every Training run with its scores, a chart per run, and the buttons to test,
  inspect, export, compare or delete runs.

Hover over a hexagon to see its numbers as a pie chart.

## Words and scores

The **Terminology** tab at the top of the page explains every word the Dashboard uses, from
*Background image* to *mAP50-95*. Type in its search box to find one.

![Terminology](../images/terminology.webp)

A few words you will meet everywhere:

| Word | Meaning |
|---|---|
| **Label** | A kind of thing the model should find, such as `ball` or `paddle` |
| **Box** | A rectangle you draw around one thing, with its Label |
| **Background image** | A picture with none of your Labels in it. The model learns from these too: they teach it what *not* to find |
| **Unannotated** | A picture nobody has drawn Boxes on yet |
| **Incomplete** | A picture checked for some Labels but not all, such as after adding a Label |
| **Discarded** | A picture you decided never to train on |
| **Training run** | One model trained on your annotations, kept with its scores |

## Project details and log

![Project details and the Project log](../images/project-details.webp)

Below the hexagons:

- **Project details**: the Project's folder, its Labels, its runs and the best one so far.
  **Edit name** gives the Project a name of its own.
- **Project log**: what happened in the Project, newest first: pictures added, annotating sessions,
  runs trained. **Bricks** shows it as a picture, **List** as text.
- **Prefer Tk windows**: tick it to annotate, inspect and sort in a separate window on this
  computer instead of over the page.
