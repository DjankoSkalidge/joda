[Docs](../README.md) › Adding pictures

# Adding pictures

A model learns from the pictures in your Pool. Good pictures to add are ones like those the model
will see later: the same places, the same light, the same distance.

## Add to Pool

Click **Add to Pool** on the Dashboard.

![The Add to Pool dialog](../images/dialog-add-to-pool.webp)

1. **Source folder**: the folder with your photos and videos. Subfolders are included. **Choose…**
   opens a folder picker.
2. **How many pictures**: how many to add this time. Start with a few hundred; you can always add
   more.
3. **Pick from**: photos, frames from videos, or both.
4. **Divide the picks among folders**: *equally per folder* gives every subfolder the same number,
   so one huge folder does not crowd out the rest.

joda picks the pictures **at random**, so the Pool is a fair sample of your folder rather than the
first few hundred files. It copies them into the Pool, turned upright, without their camera data
or location, and it never picks the same picture twice: adding again later only brings in new
ones.

Pictures that cannot help are skipped and replaced by others: unreadable files, tiny pictures,
and ones that are nearly black, nearly white or flat.

### Advanced

Under **Advanced**:

| Option | What it does |
|---|---|
| Smallest side, px | Skip pictures smaller than this (default 320) |
| Skip blurry pictures | Leave out blurry ones. Off by default: a model should see some blur, as it will in use |
| Seconds between frames of a video | How far apart two frames from one video must be |
| Frames per video, at most | So one long video does not fill the Pool |
| Never pick these files | File names or patterns, such as `IMG_*` |
| Skip folders named | Folders to leave out, such as `screenshots` |
| Seed | Repeat an earlier selection exactly |

The dialog remembers what you chose last time.

## One picture at a time

Drag a single photo or video from your file manager onto the **Pool** hexagon to add just that
one. A video gives one frame.

## Where pictures came from

The Pool panel lists the **Source folders** your pictures were picked from, with how many came
from each. Untick a folder to leave its pictures out of the next Training run, for example to see
whether a model does better without a batch of poor pictures. The pictures stay in the Pool.
