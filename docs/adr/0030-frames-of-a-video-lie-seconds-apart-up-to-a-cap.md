# Frames of a video lie seconds apart, up to a cap

add-to-pool took the frames of one video at least a tenth of its length apart, between 10% and 90% of it. Every video could give the same few frames, about 6 and never more than 9, whatever its length: a 10-second clip gave six near-identical frames once fresh Source Media ran out, and a two-hour recording only six.

So the gap is now a time: frames of one video lie at least `--frame-gap` seconds apart (default 60), still between 10% and 90% of its length. A clip whose middle 80% is shorter than the gap gives one frame; a longer video gives more. `--max-frames-per-video` (default 10) caps what one video gives. Both count the frames of earlier runs, read from the Manifest, and both are recorded in its options line. The Dashboard's add-to-pool form has both fields while video frames are picked.

| Video | Frames at most | Typically (simulated) |
|---|---|---|
| under 75 s | 1 | 1 |
| 2 min | 2 | 1.7 |
| 5 min | 5 | 3.5 |
| 10 min | 9 | 6.5 |
| 15 min | 10 | 9.4 |
| 20 min and longer | 10 | 10 |

At 60 s and a cap of 10. Random moments leave gaps too small for another frame, so a video gives fewer than fit.

- **The cap keeps ADR 0009's bound.** Frames of one video can land in train and in the Test reserve together; ADR 0009 accepted that because one video gave at most about nine frames. Without a cap, a two-hour video would give over a hundred frames of one scene. Ten keeps the leak about where it was, and also keeps the rounds that go back to videos, which ignore folder shares, from being filled by a few long ones.
- **Moments are drawn from the free time.** The window less a gap around every frame taken is a set of stretches; a moment is drawn uniformly from them, and a video is full only when none is left. Drawing a moment and retrying when it lands too close, as before, gave up well before a long video was full.
- **Length unknown**: as before, only the frame at 0 s.

## Considered Options

- **A share of the length, as before**: no setting to choose, but short clips gave near-duplicates and long videos were barely sampled.
- **No cap**: simpler, but a single long video could make up much of a Pool, and of its Test reserve, with frames of one scene.
- **The larger of the time and the share**: keeps short clips safe too, but two rules are harder to predict than one plus a cap.

## Consequences

- Pools filled before keep their frames; frames already closer than the gap just keep new frames away from them.
- A Pool of mostly short clips gets fewer pictures from them: one each, then nothing more. `--frame-gap` lowers it for a source of short clips.
