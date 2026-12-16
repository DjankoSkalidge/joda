<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/DjankoSkalidge/joda/master/brand/wordmark-on-dark.svg">
    <img src="https://raw.githubusercontent.com/DjankoSkalidge/joda/master/brand/wordmark-on-light.svg" alt="JODA" width="420">
  </picture>
</p>

# JODA

**JODA Object Detection Application**: from your own photos and videos to an object-detection model
you trained yourself, on your own machine.

![The joda Dashboard](https://raw.githubusercontent.com/DjankoSkalidge/joda/master/docs/images/dashboard.webp)

joda picks a fair selection of pictures from your folders, lets you draw Boxes on them, trains YOLO, RT-DETR or RF-DETR models, and shows you where each model goes wrong, so you know what to annotate next. All of it from one Dashboard in your browser.

- **Annotate** over the Dashboard or on a phone or tablet, starting from a model's Suggestions if
  you like. Add Labels later, or sort Boxes by Attributes such as white or orange.
- **Test fairly**: a Test reserve is kept apart from the start, so every model is scored on the same
  pictures it never learned from, and runs from different weeks compare directly.
- **Find the mistakes**: browse a model's Predictions with a confidence slider, jump from one
  mistake to the next, and send the pictures to fix back to annotating.
- **Train overnight**: queue runs; each keeps its settings and scores, to compare side by side.
- **Runs on your machine**: your pictures never leave it. The training tools run through `uv`, and
  the models are exported to ONNX.

## Get started

On Linux, or a Mac with Apple silicon, with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install --python 3.14 joda

joda init ~/projects/table_tennis --example ping_pong   # a Project to try joda on
joda serve ~/projects/table_tennis                      # opens the Dashboard
```

Then follow the [guide](https://github.com/DjankoSkalidge/joda/blob/master/docs/README.md), starting with
[Install and start](https://github.com/DjankoSkalidge/joda/blob/master/docs/guide/install.md).

## Documentation

- [The guide](https://github.com/DjankoSkalidge/joda/blob/master/docs/README.md): the Dashboard, step by step
- [GLOSSARY.md](https://github.com/DjankoSkalidge/joda/blob/master/GLOSSARY.md): the words joda uses
- [How joda works](https://github.com/DjankoSkalidge/joda/blob/master/docs/architecture.html): the ideas, the Project folder and the locks (open it in a browser from your copy; GitHub shows it as code)
- [Decisions](https://github.com/DjankoSkalidge/joda/blob/master/docs/adr/README.md): why joda works the way it does
- [Develop](https://github.com/DjankoSkalidge/joda/blob/master/docs/development.md): tests and linting

## License

joda is under the [MIT License](https://github.com/DjankoSkalidge/joda/blob/master/LICENSE). The training tools it runs, such as Ultralytics (AGPL-3.0),
are separate programs with their own licenses.
