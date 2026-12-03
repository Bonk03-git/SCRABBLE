import cv2
import numpy as np

from scrabble.ocr import GLYPH_PX, LETTERS, TILE_SHARE, cream_share, glyph, read_cell
from scrabble.tiles import BLANK, CELL_PAD, CELL_PX, EMPTY

SIDE = CELL_PX + 2 * CELL_PAD
CREAM = (170, 215, 235)          # BGR of a tile
TEAL = (110, 110, 20)            # BGR of the board


def tile(letter=True):
    """A padded cell crop with a cream tile, a dark L-shaped letter and a value digit."""
    crop = np.full((SIDE, SIDE, 3), CREAM, np.uint8)
    if letter:
        cv2.rectangle(crop, (36, 30), (41, 62), (60, 50, 30), -1)    # the L's stem
        cv2.rectangle(crop, (36, 58), (56, 62), (60, 50, 30), -1)    # its foot
        cv2.putText(crop, "1", (62, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (60, 50, 30), 1)
    return crop


def test_letters_are_the_polish_set():
    assert len(LETTERS) == 32 and "Ą" in LETTERS and "Ż" in LETTERS and BLANK not in LETTERS


def test_cream_share_tells_tiles_from_the_board():
    assert cream_share(tile()) > TILE_SHARE
    assert cream_share(np.full((SIDE, SIDE, 3), TEAL, np.uint8)) < TILE_SHARE


def test_glyph_keeps_the_letter_and_drops_the_digit():
    shape = glyph(tile())
    assert shape is not None and shape.shape[0] == GLYPH_PX
    ys, xs = np.nonzero(shape < 128)
    assert xs.max() - xs.min() < 0.8 * GLYPH_PX       # the L alone, not the digit to its right


def test_plain_tile_has_no_glyph():
    assert glyph(tile(letter=False)) is None


class Reader:
    """Stands in for EasyOCR: always reads the given text."""
    def __init__(self, text, conf=0.9):
        self.text, self.conf = text, conf

    def recognize(self, image, **kwargs):
        return [(None, self.text, self.conf)] if self.text else []


def test_read_cell():
    assert read_cell(Reader("L"), np.full((SIDE, SIDE, 3), TEAL, np.uint8))[0] == EMPTY
    assert read_cell(Reader("L"), tile(letter=False))[0] == BLANK
    assert read_cell(Reader("L"), tile()) == ("L", 0.9)
    assert read_cell(Reader(""), tile())[0] == BLANK          # nothing read: a blank
    assert read_cell(Reader("LI"), tile())[0] == BLANK        # not one letter
