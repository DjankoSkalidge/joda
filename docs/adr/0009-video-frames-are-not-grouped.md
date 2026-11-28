# Video frames are not grouped across Splits

Supersedes ADR 0004. Its bound on frames per video is now ADR 0030's.

ADR 0004 kept all frames of one video in one Split, so near-duplicate frames could not leak between train and the Splits a model is scored on. Images are now divided one by one, without Source groups. The leak this allows is small: add-to-pool takes frames of one video at least a tenth of its length apart, so one video gives at most about nine frames, and it only goes back to a video once fresh Source Media has run out. And it is mostly harmless for what scores are used for: every Training run is scored on the same Test reserve (ADR 0008), so a leak flatters every run about equally. The absolute score may be a little optimistic, but the comparison between runs stays fair. Grouping, meanwhile, kept complicating every Split decision: the `--count` and Background ratio logic, and now the Test reserve.

## Consequences

- Accepted risk: a static video (on a tripod, say) whose frames still look alike a tenth of its length apart, and frames added by hand or through merge that are closer together than add-to-pool would pick them.
- The Manifest stays, but only so add-to-pool never picks a source twice; nothing about Splits reads it any more.
