# Boxes store Label names, not class IDs

YOLO identifies classes by integer ID, but in the Metadata file each Box stores its Label *name* (with YOLO-style normalised `cx, cy, w, h` geometry). Class IDs are derived from the Label set order only at export by the structuring tool. This keeps every Annotation valid if the Label set is later extended or reordered, at the cost of the Metadata file not being directly YOLO-format.
