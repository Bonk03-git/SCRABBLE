"""Tile reader with OCR instead of a trained classifier: which tile is in each board cell.

Each cell is read in three steps, with no training on this board's tiles:
1. Tile or empty: the share of cream (tile-coloured) pixels in the middle of the cell. The board's
   squares are teal, salmon, red and blue, so a tile stands out by colour.
2. The letter's shape: dark strokes in the cell are thresholded and the letter is the stroke-sized
   component nearest the cell's centre, with the small components just above it (dots, accents) and
   just below it (ogonki). The value digit, the tile's edges and neighbouring tiles are left out.
   A tile with no letter shape is a blank.
3. The letter: EasyOCR's recognizer (the Polish model) reads the letter's shape drawn black on white,
   limited to the 32 letters of the Polish set.

`read_board` and `draw_read` take and return the same as in scrabble.letters, so either reader can be
used. Usage:
  python -m scrabble.ocr evaluate [--cells DIR] [--per-class N]   # accuracy on the labelled cells
  python -m scrabble.ocr predict [IMAGES_DIR_OR_FILE]             # read boards from photos
"""

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from scrabble.board import CELLS, browse, cell_crops, rectify, side_by_side
from scrabble.letters import draw_read  # noqa: F401  (same drawing for both readers)
from scrabble.tiles import BLANK, CELL_PAD, CELL_PX, EMPTY, TILE_COUNTS, TILES_DIR, class_name

LETTERS = "".join(letter for letter, _ in TILE_COUNTS if letter != BLANK)
TILE_SHARE = 0.35          # a cell is a tile when this share of its middle is cream
GLYPH_PX = 48              # letter height given to the recognizer
# White margins left and right of the letter; each is read and the surer answer is kept. Narrow
# margins are needed for I (with wide ones the recognizer reads a lone bar as nothing), wide ones
# suit round letters such as O.
SIDE_MARGINS = (10, 16)


# --- tile or empty ----------------------------------------------------------

def cream_share(crop):
    """Share of cream (tile-coloured) pixels in the middle of a padded cell crop."""
    pad = (crop.shape[0] - CELL_PX) // 2 + CELL_PX * 10 // 64
    middle = crop[pad:crop.shape[0] - pad, pad:crop.shape[1] - pad]
    h, s, v = cv2.split(cv2.cvtColor(middle, cv2.COLOR_BGR2HSV))
    cream = (h >= 14) & (h <= 35) & (s >= 25) & (s <= 150) & (v >= 110)
    return float(cream.mean())


# --- the letter's shape -----------------------------------------------------

def glyph(crop):
    """The letter in a padded cell crop, black on white, GLYPH_PX high and cropped tight, or None."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    n, mid = gray.shape[0], gray.shape[0] / 2
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(ink, connectivity=8)

    # The letter's body: stroke-sized, inside the crop, nearest the centre.
    body, best = None, 0.0
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < 30 or not 0.28 * CELL_PX <= h <= 0.8 * CELL_PX or w > 0.8 * CELL_PX:
            continue
        if x == 0 or y == 0 or x + w >= n or y + h >= n:        # runs out of the crop: an edge or a neighbour
            continue
        if area > 0.85 * w * h and min(w, h) > 0.25 * CELL_PX:  # a filled patch, not a stroke
            continue
        dist = np.hypot(*(centres[i] - mid)) / CELL_PX
        if dist <= 0.4 and area * (1.2 - dist) > best:
            body, best = i, area * (1.2 - dist)
    if body is None:
        return None

    # Diacritics: small parts just above the body (dots, accents) or at its bottom (ogonki).
    x, y, w, h, _ = stats[body]
    keep = [body]
    for i in range(1, count):
        xi, yi, wi, hi, area = stats[i]
        cx = centres[i][0]
        if i == body or area < 4 or hi > 0.6 * h:
            continue
        above = y - 0.45 * h <= yi and yi + hi <= y + 3 and x - 2 <= cx <= x + w + 2 and wi <= w + 4
        below = yi >= y + 0.6 * h and yi + hi <= y + 1.45 * h and x <= cx <= x + 0.92 * w and wi < 0.6 * w
        if above or below:
            keep.append(i)

    mask = np.isin(labels, keep)
    ys, xs = np.nonzero(mask)
    out = np.where(mask, 0, 255).astype(np.uint8)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = GLYPH_PX / out.shape[0]
    return cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


# --- reading ----------------------------------------------------------------

def load_model(path=None, device="cpu"):
    """The EasyOCR reader (Polish). Its weights are downloaded to ~/.EasyOCR on first use."""
    import easyocr
    return easyocr.Reader(["pl"], gpu=device == "cuda", verbose=False)


def read_cell(reader, crop):
    """(symbol, confidence) of one padded cell crop: a letter, BLANK or EMPTY."""
    share = cream_share(crop)
    if share < TILE_SHARE:
        return EMPTY, 1.0 - share / TILE_SHARE / 2
    shape = glyph(crop)
    if shape is None:
        return BLANK, min(1.0, share)
    best = BLANK, 0.0              # a shape the recognizer can't read as one letter
    for side in SIDE_MARGINS:
        image = cv2.copyMakeBorder(shape, 12, 12, side, side, cv2.BORDER_CONSTANT, value=255)
        found = reader.recognize(image, allowlist=LETTERS, detail=1, decoder="greedy")
        text = found[0][1].strip() if found else ""
        if len(text) == 1 and found[0][2] > best[1]:
            best = text, float(found[0][2])
    return best


def read_board(reader, image, board_corners, device="cpu"):
    """CELLS x CELLS grids of tile symbols ('.' = empty, '?' = blank) and their confidences."""
    crops = cell_crops(image, board_corners, CELL_PX, CELL_PAD)
    read = [read_cell(reader, crops[r, c]) for r in range(CELLS) for c in range(CELLS)]
    labels = np.array([s for s, _ in read]).reshape(CELLS, CELLS)
    return labels, np.array([p for _, p in read]).reshape(CELLS, CELLS)


# --- commands ---------------------------------------------------------------

def evaluate(args):
    """Accuracy on the labelled cells cut from the tile layout photos (dataset/tiles/cells)."""
    reader = load_model()
    folder = Path(args.cells)
    symbols = [s for s, _ in TILE_COUNTS] + [EMPTY]
    correct = total = 0
    mistakes = Counter()
    t0 = time.time()
    for symbol in symbols:
        paths = sorted((folder / class_name(symbol)).glob("*.png"))
        if args.per_class:
            paths = paths[::max(1, len(paths) // args.per_class)][:args.per_class]
        right = 0
        for path in paths:
            got, _ = read_cell(reader, cv2.imread(str(path)))
            right += got == symbol
            if got != symbol:
                mistakes[(symbol, got)] += 1
        correct, total = correct + right, total + len(paths)
        print(f"{class_name(symbol):7s} {right:5d} / {len(paths):5d}")
    print(f"\n{correct} of {total} cells read correctly ({correct / max(total, 1):.1%}), "
          f"{(time.time() - t0) / max(total, 1) * 1000:.1f} ms per cell")
    print("Most common mistakes (true -> read):",
          ", ".join(f"{t}->{g} x{k}" for (t, g), k in mistakes.most_common(15)) or "none")


def predict(args):
    from scrabble.corners import draw, load_model as load_corner_model, predict_corners
    corner_model, reader = load_corner_model(), load_model()

    def view(image):
        corners, conf = predict_corners(corner_model, image)
        labels, prob = read_board(reader, image, corners)
        print("\n".join(" ".join(row) for row in labels), end="\n\n")
        return side_by_side(draw(image, corners, conf), draw_read(rectify(image, corners, CELL_PX), labels, prob))

    browse(args.path, "ocr", view)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--cells", default=str(TILES_DIR / "cells"))
    e.add_argument("--per-class", type=int, default=0, help="read at most N cells of each class (0 = all)")
    p = sub.add_parser("predict")
    p.add_argument("path", nargs="?", default="test_photos")
    args = parser.parse_args()
    evaluate(args) if args.command == "evaluate" else predict(args)


if __name__ == "__main__":
    main()
