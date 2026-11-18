# Annotation tool rewrites EXIF-rotated source images in place

Box coordinates are relative to the image as displayed with its EXIF orientation applied. To guarantee the Metadata file and the files on disk never disagree, the annotation tool physically rotates any image with a non-identity EXIF orientation tag and removes the tag — in place, on Save & Next or Lose, before writing the Annotation. Images without a rotating tag are never touched; Skip never modifies files.

## Considered Options

- **Leave originals untouched, rotate copies in the structuring tool**: rejected so that the dataset folder itself is the single source of truth and any downstream tool reading it sees coordinates that match the pixels.

## Consequences

- Rotated JPEGs are re-encoded, so a small quality loss is accepted for those files.
- Users should be told the tool modifies source images.
