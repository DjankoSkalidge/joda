// The machine-learning words the Dashboard uses, for its Terminology panel. Project words (Pool,
// Box, Label, Background image, …) are defined in GLOSSARY.md; the few here are the ones a score
// or setting needs to be understood.

export type Term = { term: string; also?: string; text: string };
export type TermGroup = { title: string; terms: Term[] };

export const TERM_GROUPS: TermGroup[] = [
  {
    title: "Training",
    terms: [
      {
        term: "Epoch",
        text: "One pass of training over every image in the train Split. A run trains for many epochs and is scored on val after each one.",
      },
      {
        term: "Patience",
        text: "Stop early after this many epochs in a row without improving on val, instead of training for every planned epoch.",
      },
      {
        term: "Batch",
        text: "How many images the model learns from at once. Below 1 it is the share of GPU memory to fill, and the number of images is worked out from that.",
      },
      {
        term: "Image size",
        also: "imgsz",
        text: "The size images are scaled to before the model sees them, a multiple of 32. Larger finds smaller objects, but needs more GPU memory and time.",
      },
      {
        term: "Pretrained model",
        also: "weights",
        text: "A model already trained on a large public dataset, that a run starts from and adapts to your Labels. Sizes n → s → m → l → x find more but are slower.",
      },
      {
        term: "Model family",
        text: "The kind of detection model: YOLO or RT-DETR (a transformer). It decides the models to pick from and some training settings.",
      },
      {
        term: "Optimizer",
        also: "lr0, warmup",
        text: "How the model's weights are adjusted after each batch. lr0 is the learning rate it starts with; warmup raises it gently over the first epochs.",
      },
      {
        term: "Seed",
        text: "The starting number for random choices, such as which images go to val. The same seed makes the same choices again.",
      },
      {
        term: "Cache",
        text: "Keeping the images in memory (ram) during training, so they are not read from disk every epoch.",
      },
    ],
  },
  {
    title: "Splits",
    terms: [
      {
        term: "train Split",
        text: "The images the model learns from.",
      },
      {
        term: "val Split",
        also: "validation",
        text: "Images kept out of learning and scored after every epoch, to follow progress and pick the best epoch. Drawn anew for each run.",
      },
      {
        term: "test Split",
        text: "A copy of the Test reserve, scored once at the end. The same images for every run, so their scores compare.",
      },
      {
        term: "Share to val",
        text: "The fraction of the annotated images (outside the Test reserve) that goes to val rather than train.",
      },
      {
        term: "Background ratio",
        text: "The fraction of each Split that is Background images: images with no Boxes, which teach the model what not to find.",
      },
    ],
  },
  {
    title: "Scores",
    terms: [
      {
        term: "Prediction",
        text: "A rectangle the model proposes, with a Label and a confidence. A Box is drawn by a person; a Prediction by a model.",
      },
      {
        term: "Confidence",
        text: "How sure the model is of a Prediction, from 0 to 1.",
      },
      {
        term: "Confidence threshold",
        text: "The lowest confidence a Prediction needs to count. A setting, not a score: higher is not better. Each run records the one where its F1 is best, and each Label's own: where that Label's F1 was best on val.",
      },
      {
        term: "IoU",
        also: "intersection over union",
        text: "How well a Prediction overlaps a Box: the shared area divided by their combined area. 1 is a perfect fit, 0 no overlap.",
      },
      {
        term: "Precision",
        text: "Of the Predictions the model makes, the share that are right. Low precision: it finds things that are not there.",
      },
      {
        term: "Recall",
        text: "Of the Boxes in the images, the share the model finds. Low recall: it misses things.",
      },
      {
        term: "F1",
        text: "Precision and recall in one number (their harmonic mean); high only when both are. Measured at the run's Confidence threshold.",
      },
      {
        term: "mAP50",
        text: "Mean average precision, with a Prediction counted right when its IoU with a Box is at least 0.5. Covers every confidence, so needs no threshold.",
      },
      {
        term: "mAP50-95",
        text: "mAP averaged over IoU 0.50 to 0.95, so it also rewards Predictions that fit their Box tightly. The main score the Dashboard ranks runs by.",
      },
      {
        term: "Per Label",
        text: "A score worked out for one Label alone. The row 'all' averages over every Label.",
      },
    ],
  },
  {
    title: "Results",
    terms: [
      {
        term: "Best weights",
        also: "best.pt",
        text: "The model's weights from the epoch that scored best on val: best.pt for YOLO and RT-DETR, checkpoint_best_total.pth for RF-DETR. This is the model that is tested, exported and inspected.",
      },
      {
        term: "last.pt",
        text: "The weights from the last epoch trained, which YOLO and RT-DETR runs keep beside best.pt.",
      },
      {
        term: "Export",
        also: "ONNX",
        text: "Saving the best weights as an ONNX file, a standard model format that Inspect runs without the training tools.",
      },
      {
        term: "GPU",
        text: "The graphics card that training and testing run on. One run uses it at a time, so a test waits for training to finish.",
      },
    ],
  },
];
