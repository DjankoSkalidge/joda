# joda's logo

The O is for Object: a hexagon like the Dashboard's, inside the corners of a detection Box. On its
own it is the icon.

| File | For |
|---|---|
| `wordmark-on-dark.svg`, `wordmark-on-light.svg` | the name, on a dark or a light background |
| `wordmark-white.svg`, `wordmark-black.svg` | the name in one colour |
| `mark-on-dark.svg`, `mark-on-light.svg` | the O in its Box, without a tile |
| `mark-white.svg`, `mark-black.svg` | the same in one colour |
| `icon.svg` | the icon, on its rounded black tile |
| `icon-square.svg` | the icon for systems that round the tile themselves, such as iOS |
| `favicon.svg`, `favicon.ico` | a thicker drawing for browser tabs; use it below 48 px |
| `social-preview.svg` | the picture GitHub shows with a link (1280 × 640) |

`png/` has PNGs of these in common sizes.

Colours: pink `#ff7ab8`, rose `#ff4d8f`, red `#ff2e3c`, the Dashboard's own three, with white and black.

Don't edit the drawings by hand. Change `make_brand.py` and run `python3 brand/make_brand.py`; it
also writes the pages' copies, `favicon.svg` and `apple-touch-icon.png` in `frontend/src/`. Afterwards
copy `png/icon-512.png` to `logo.png`, and run `npm run build` in `frontend/`.
