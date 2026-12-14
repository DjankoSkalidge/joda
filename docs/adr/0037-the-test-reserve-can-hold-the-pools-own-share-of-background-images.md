# The Test reserve can hold the Pool's own share of Background images

ADR 0008 counts the Test reserve's Background images against a `background_ratio`: a share of the reserve, set to the share of empty pictures the model will meet in use. That needs a number one may not have, and once picked it fixes the reserve's mix whatever the Pool holds: a Pool with many Background images still reserves only a few of them, and one with few can fall short. Often the honest answer is "as many as the Pool has": the same share of the Background images as of the images with Boxes, so the reserve holds the Pool's own mix.

So `background_ratio` may also be `proportional`, and that is the default for a new Pool: no ratio is enforced unless one is asked for. Only a share passed with `--reserve-backgrounds R`, at init or at a Reshuffle, sets an enforced ratio, and only an enforced ratio is checked: refused at a Reshuffle when there are too few Background images, and warned about when a Training set's reserve falls short. `--reserve-backgrounds proportional`, and the Dashboard's Reshuffle dialog as "Same share of the Background images", go back to the default.

## What proportional means

- **At a Reshuffle** the new reserve takes `fraction` × the annotated images with Boxes, as before, and `fraction` × the annotated Background images, rounded, at random from those not reserved now. When too few of them are not reserved now, it takes them all, with a warning, as the Pool's own ratio does (ADR 0035): there is no highest setting to name.
- **When annotate decides an image**, a Background image is decided as an image with Boxes is: reserved with chance `fraction`, forced to stay within 2 behind and 1 ahead of `fraction` × the decided Background images. Its target no longer depends on the images with Boxes, so the order caveat of ADR 0008 does not apply to it.
- **It stays** until a later Reshuffle, or init before the first image is decided, sets a share. A Reshuffle without `--reserve-backgrounds` keeps it.
- **Pools made before** keep the share they hold, 0.1 if it was never chosen, as an enforced ratio: the file cannot tell a chosen 0.1 from the old default. A Reshuffle with `--reserve-backgrounds proportional` moves one to the default. A version 1 Pool, which holds no share, takes the default.
- **Building a Training set** no longer warns that the reserve is short of Background images: it has no ratio of its own to fall short of. `--backgrounds` for train and val is unchanged.

## The Metadata file

`background_ratio` (`negative_ratio` until version 5, ADR 0042) holds the string `"proportional"`, in the Test reserve and in earlier draws. That needs version 4, which an older joda refuses as unsupported rather than as damaged. As with version 3 (ADR 0035), a Pool is written in the oldest version that holds it: 4 only while the reserve or an earlier draw is proportional, and version 4 always records the Reserve draw. As proportional is the default, a new Pool is written in version 4 from the start, so an older joda cannot open it. Since ADR 0042 every Pool is written in version 5.

## Considered Options

- **Store the share a proportional draw ended up with**, as an ordinary ratio: no new version, but images annotated later would be counted against a number that only held on the day of the draw, and the setting would be gone.
- **A separate flag** (`--reserve-backgrounds-proportional`): a second flag that excludes the first; one setting with one more value says the same thing.
- **No ratio (`null`)**: shorter, but `null` already means "keep the current setting" in the Dashboard's Reshuffle request.
