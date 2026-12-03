"""Local web app for trying the whole pipeline on photos and seeing the results.

Usage (from the repository root):
  ./start app
  python -m streamlit run scrabble/app.py

Game (the default, on test_photos/gameplay/1): photos of the board after each move, in name order
(2 before 10). Step through the moves and see who played which words, how every word's points
were counted (tile values, premium squares) and the running totals. Every word shows whether the
dictionary of word games on sjp.pl allows it (scrabble.words; answers are cached in
dataset/words.json), and a move the clock's players challenged and took back is shown as a loss.
A refused move can be accepted anyway (its tiles go on the board for 0 points).
Single photo: one photo at a time, with the detected corners and grid, the rectified board with
the read tiles (unsure ones in red) and the board as a clean digital grid.

Photos come from a folder under test_photos/ or dataset/camera/, from files uploaded in the
browser, or (in the Single photo view) from the computer's camera. A folder with the clock's record
(game.json, from ./start clock) is replayed as the clock scored it: its players, and who played
each photo, come from the record.
With "Follow the clock's game" (on when the URL has ?game=live, as the clock's "Game preview" link
does), the app shows the clock's newest game in dataset/camera/ and its newest move, and updates
itself after every move.
"""

import hashlib
import html
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from scrabble.board import CELLS, IMAGE_EXTS, rectify
from scrabble.corners import draw, fit, load_model as load_corner_model, predict_corners
from scrabble.game import (BINGO, LETTER_BONUS, OUT, PREMIUMS, RACK, RECORD, VALUES, WORD_BONUS, Game, MoveError,
                           cell_of, drop_isolated, end_text, final_scores, load_record, natural_key, value)
from scrabble.ocr import draw_read, load_model, read_board
from scrabble.words import Dictionary
from scrabble.tiles import EMPTY, ROW_NAMES, CELL_PX

PHOTOS_ROOT = Path("test_photos")
CAMERA_ROOT = Path("dataset/camera")         # the clock's games taken with a camera
DEFAULT_FOLDER = PHOTOS_ROOT / "gameplay" / "1"
DEFAULT_CORNER_MODEL = "corners.pt"
UNSURE = 0.7                    # same threshold as the red tiles in draw_read
GAME, PHOTO = "Game", "Single photo"
LIVE_CHECK = 2                  # s between looks for a new move in the followed game
# Premium squares as printed on the board: (short name, name, colour, text colour).
PREMIUM_STYLE = {
    "W": ("TW", "triple word", "#d9463b", "#fff"),
    "w": ("DW", "double word", "#f2aea3", "#5a1d16"),
    "L": ("TL", "triple letter", "#2f6fc0", "#fff"),
    "l": ("DL", "double letter", "#a9cdeb", "#123a5c"),
}
PLAYER_COLOURS = ["#c8372d", "#2f6fc0", "#c98a00", "#7a4bb5"]
BONUS = LETTER_BONUS | WORD_BONUS
# All sizes on the board are in cqw (percent of the board's width), so it scales with its column.
CSS = """
<style>
.brand {display: flex; gap: 3px; margin: 0 0 4px}
.brand span {position: relative; width: 27px; height: 30px; line-height: 30px; text-align: center;
             border-radius: 4px; font: 800 17px sans-serif; color: #2a2118;
             background: linear-gradient(160deg, #fbefcf, #ecd49c); box-shadow: 0 2px 0 #b8955a}
.brand sub {position: absolute; right: 2px; bottom: 1px; font-size: 7px; line-height: 7px}
.tagline {font-size: 13px; color: #7a705f; margin: 6px 0 2px}

.board-wrap {container-type: inline-size; max-width: 660px; margin: 0 auto}
.board {box-sizing: border-box; display: grid; grid-template-columns: 4cqw repeat(15, minmax(0, 1fr)); gap: .45cqw; padding: 1.6cqw 2cqw 2cqw 1.2cqw;
        background: #0e4b43; border-radius: 2cqw; box-shadow: 0 1.5cqw 4cqw rgba(30, 20, 0, .25),
        inset 0 0 0 .5cqw #0a3a34; font-family: sans-serif; user-select: none}
.board .hd {display: flex; align-items: center; justify-content: center; font-size: 1.9cqw; color: #8fc3b8}
.board .sq {position: relative; aspect-ratio: 1; border-radius: .7cqw; background: #1e7a6b;
            display: flex; align-items: center; justify-content: center; font-size: 1.7cqw; font-weight: 700}
.board .sq.star {font-size: 3.4cqw}
.board .tile {background: linear-gradient(160deg, #fbefcf, #ecd49c); color: #2a2118; font-size: 3.7cqw;
              font-weight: 800; box-shadow: 0 .35cqw 0 #b8955a, 0 .5cqw .9cqw rgba(0, 0, 0, .35)}
.board .tile sub {position: absolute; right: .45cqw; bottom: .15cqw; font-size: 1.45cqw; font-weight: 600}
.board .tile.word {box-shadow: 0 0 0 .32cqw #ffd44d, 0 .35cqw 0 #b8955a}
.board .tile.new {background: linear-gradient(160deg, #fff4b8, #ffd34a); z-index: 1;
                  box-shadow: 0 0 0 .45cqw #f08c00, 0 .6cqw 1.2cqw rgba(0, 0, 0, .45)}
.board .tile.ghost {background: rgba(251, 239, 207, .55); color: #5e1410; box-shadow: none;
                    outline: .4cqw dashed #ff6b5e; outline-offset: -.2cqw}
/* a blank given a letter (lower case on the board): the letter misty, the tile framed with a dashed line */
.board .tile.blank {background: #f6eedb; color: rgba(42, 33, 24, .42); text-shadow: 0 0 .5cqw rgba(42, 33, 24, .45);
                    outline: .3cqw dashed #8a7b5c; outline-offset: -.6cqw}
.board .tile.misread {box-shadow: 0 0 0 .5cqw #e5332a, 0 .35cqw 0 #b8955a}
.board .tile.unsure {color: #c0161b}
.board .tile.unsure::after {content: ""; position: absolute; left: .55cqw; bottom: .55cqw; width: 1cqw; height: 1cqw;
                            border-radius: 50%; background: #e5332a}
.board .badge {position: absolute; left: .25cqw; top: .2cqw; font-size: 1.25cqw; line-height: 1.6cqw;
               padding: 0 .35cqw; border-radius: .4cqw}

.legend {display: flex; flex-wrap: wrap; justify-content: center; gap: 6px 16px; max-width: 660px;
         margin: 12px auto 0; font: 12.5px sans-serif; color: #5c5547}
.legend .chip {display: inline-block; width: 24px; height: 18px; line-height: 18px; border-radius: 4px;
               margin-right: 5px; vertical-align: middle; text-align: center; font-size: 9px; font-weight: 800}
.legend .chip.tile {background: linear-gradient(160deg, #fbefcf, #ecd49c); box-shadow: 0 1px 0 #b8955a}
.legend .chip.new {background: linear-gradient(160deg, #fff4b8, #ffd34a); box-shadow: 0 0 0 2px #f08c00}
.legend .chip.word {box-shadow: 0 0 0 2px #ffd44d}
.legend .chip.misread {box-shadow: 0 0 0 2px #e5332a}
.legend .chip.ghost {background: rgba(251, 239, 207, .6); outline: 2px dashed #ff6b5e; outline-offset: -1px}
.legend .chip.unsure {color: #c0161b}
.legend .chip.blank {background: #f6eedb; color: rgba(42, 33, 24, .45); outline: 1px dashed #8a7b5c; outline-offset: -3px}

.players {display: flex; flex-wrap: wrap; gap: 12px; margin: 0 0 4px; font-family: sans-serif}
.player {flex: 1 1 190px; display: flex; align-items: center; gap: 14px; padding: 12px 16px; border-radius: 14px;
         background: #fffdf7; border: 1px solid #e6dcc6; box-shadow: 0 1px 3px rgba(60, 40, 0, .06)}
.player.active {border-color: var(--c); box-shadow: inset 0 0 0 1px var(--c), 0 4px 14px rgba(60, 40, 0, .1)}
.avatar {flex: none; width: 42px; height: 42px; border-radius: 50%; background: var(--c); color: #fff;
         display: flex; align-items: center; justify-content: center; font: 800 19px sans-serif}
.avatar.sm {width: 30px; height: 30px; font-size: 14px}
.player .name {font-size: 14px; color: #6b6457; white-space: nowrap; overflow: hidden; text-overflow: ellipsis}
.player .score {font-size: 30px; font-weight: 800; line-height: 1.05; color: #2b2a26}
.player .delta {display: inline-block; vertical-align: middle; margin-left: 8px; padding: 1px 8px; border-radius: 99px;
                font-size: 13px; font-weight: 700; color: #17693f; background: #dff3e6}
.player .state {margin-left: auto; text-align: right; font-size: 11px; font-weight: 700; letter-spacing: .06em;
                text-transform: uppercase; color: var(--c)}

.move-head {display: flex; align-items: center; gap: 12px; margin: 2px 0 12px; font-family: sans-serif}
.move-head .kicker {font-size: 12px; color: #8a8170; text-transform: uppercase; letter-spacing: .06em}
.move-head .kicker .file {text-transform: none; letter-spacing: 0}
.move-head .who {font-size: 22px; font-weight: 800; color: #2b2a26; line-height: 1.15}
.pill {margin-left: auto; padding: 4px 12px; border-radius: 99px; font-size: 13px; font-weight: 700; white-space: nowrap}
.pill.ok {background: #dff3e6; color: #17693f}
.pill.bad {background: #fde3e1; color: #a3231b}
.pill.warn {background: #fff0c9; color: #8a5a00}
.pill.pass {background: #ece7dc; color: #5c5547}

.card {background: #fffdf7; border: 1px solid #e6dcc6; border-radius: 12px; padding: 12px 14px 10px;
       margin: 0 0 10px; font-family: sans-serif}
.card .title {display: flex; align-items: baseline; gap: 10px; margin-bottom: 10px}
.card .word {font-size: 19px; font-weight: 800; letter-spacing: .08em; color: #2b2a26}
.card .where {font-size: 12px; color: #8a8170}
.card .score {margin-left: auto; font-size: 22px; font-weight: 800; color: #17695d}
.card .verdict {font-size: 11px; font-weight: 700; padding: 1px 8px; border-radius: 99px; white-space: nowrap}
.card .verdict.yes {background: #dff3e6; color: #17693f}
.card .verdict.no {background: #fde3e1; color: #a3231b}
.card .verdict.unknown {background: #ece7dc; color: #5c5547}
.card .tiles {display: flex; flex-wrap: wrap; gap: 6px; align-items: flex-start}
.card .t {width: 44px; text-align: center}
.card .face {position: relative; height: 40px; line-height: 40px; border-radius: 5px; font-size: 21px; font-weight: 800;
             color: #2a2118; background: linear-gradient(160deg, #fbefcf, #ecd49c); box-shadow: 0 2px 0 #b8955a}
.card .face.new {background: linear-gradient(160deg, #fff4b8, #ffd34a); box-shadow: 0 0 0 2px #f08c00, 0 2px 0 #b8955a}
.card .face.old {filter: saturate(.4); opacity: .7}
.card .face.blank {background: #f6eedb; color: rgba(42, 33, 24, .42); text-shadow: 0 0 2px rgba(42, 33, 24, .5);
                   outline: 1.5px dashed #8a7b5c; outline-offset: -4px}
.card .word .bl {color: #9a8f7a; text-decoration: underline dashed; text-underline-offset: 3px}
.card .face sub {position: absolute; right: 3px; bottom: -11px; font-size: 9px; font-weight: 600}
.card .pts {font-size: 12px; margin-top: 3px; color: #2b2a26}
.card .tag {display: inline-block; font-size: 9px; font-weight: 800; padding: 0 4px; border-radius: 3px; margin-top: 2px}
.card .tag.plain {color: #a39a88; font-weight: 600; white-space: nowrap}
.card .sum {margin-top: 8px; padding-top: 8px; border-top: 1px dashed #e6dcc6; font: 12.5px monospace; color: #5c5547}
.total {display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 10px 16px;
        border-radius: 12px; background: #17695d; color: #fff; font: 14px sans-serif}
.total b {font-size: 24px}

.chips {display: flex; flex-wrap: wrap; gap: 6px; font: 13px sans-serif}
.chips span {padding: 3px 10px; border-radius: 99px; background: #fde3e1; color: #a3231b}
.chips b {color: #2b2a26}
</style>
"""


# --- models and reading -----------------------------------------------------

@st.cache_resource
def models(corner_path):
    return load_corner_model(corner_path), load_model()


@st.cache_resource
def dictionary():
    return Dictionary()


@st.cache_data(max_entries=300, show_spinner=False)
def analyse(name, data, reading):
    """Corners, read board and preview images of one photo (given as file bytes).
    `reading` is (corner model path, whether to fit the grid to the board's printed lines)."""
    corner_path, fit_grid = reading
    # cv2.imread applies the EXIF orientation of phone photos, like the labels; go through a file.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"photo{Path(name).suffix or '.jpg'}"
        path.write_bytes(data)
        image = cv2.imread(str(path))
    if image is None:
        return None
    corner_model, model = models(corner_path)
    corners, conf = predict_corners(corner_model, image, fit=fit_grid)
    labels, prob = read_board(model, image, corners)
    small = fit(image, 1000)
    s = small.shape[0] / image.shape[0]
    return {
        "photo": cv2.cvtColor(draw(small, corners * s, conf), cv2.COLOR_BGR2RGB),
        "board": cv2.cvtColor(draw_read(rectify(image, corners, CELL_PX), labels, prob), cv2.COLOR_BGR2RGB),
        "labels": labels, "prob": prob, "conf": conf,
    }


# --- drawing ----------------------------------------------------------------

def tag(premium, cls="badge"):
    short, name, colour, text = PREMIUM_STYLE[premium]
    return f'<span class="{cls}" style="background:{colour};color:{text}" title="{name}">{short}</span>'


def board_html(board, prob=None, new=(), words=(), misread=(), ghosts=None):
    """The board as a digital grid: premium squares named and in colour, tiles with their values.
    `new` tiles (this move) are yellow and show the premium square under them; other tiles of
    the move's `words` get a yellow frame. `ghosts` ({cell: symbol}) are tiles read in the photo
    that the game did not put on the board (a refused move)."""
    ghosts = ghosts or {}
    cells = ['<div class="hd"></div>'] + [f'<div class="hd">{c + 1}</div>' for c in range(CELLS)]
    for r in range(CELLS):
        cells.append(f'<div class="hd">{ROW_NAMES[r]}</div>')
        for c in range(CELLS):
            symbol, premium, where = board[r][c], PREMIUMS[r][c], f"{ROW_NAMES[r]}{c + 1}"
            if symbol == EMPTY and (r, c) in ghosts:
                symbol = ghosts[r, c]
                cells.append(f'<div class="sq tile ghost" title="{where}: read in the photo, not on the board">'
                             f"{html.escape(symbol)}<sub>{VALUES.get(symbol, '')}</sub></div>")
                continue
            if symbol == EMPTY:
                if premium == ".":
                    cells.append(f'<div class="sq" title="{where}"></div>')
                else:
                    short, name, colour, text = PREMIUM_STYLE[premium]
                    star = (r, c) == (CELLS // 2, CELLS // 2)
                    cells.append(f'<div class="sq{" star" if star else ""}" style="background:{colour};color:{text}" '
                                 f'title="{where}: {name}">{"&#9733;" if star else short}</div>')
                continue
            classes = ["sq", "tile"]
            if symbol.islower():          # a blank given a letter
                classes.append("blank")
            if (r, c) in new:
                classes.append("new")
            elif (r, c) in words:
                classes.append("word")
            if prob is not None and prob[r][c] < UNSURE:
                classes.append("unsure")
            if (r, c) in misread:
                classes.append("misread")
            badge = tag(premium) if (r, c) in new and premium != "." else ""
            title = where + (": blank" if symbol.islower() else "") + (f": {prob[r][c]:.0%} sure" if prob is not None else "")
            cells.append(f'<div class="{" ".join(classes)}" title="{title}">{badge}{html.escape(symbol.upper())}'
                         f"<sub>{value(symbol)}</sub></div>")
    return f'<div class="board-wrap"><div class="board">{"".join(cells)}</div></div>'


def legend_html(*states):
    """Premium squares, then the tile `states` that the board above can show."""
    items = [f'<span><span class="chip" style="background:{colour};color:{text}">{short}</span>{name} '
             f'({"letter" if p in LETTER_BONUS else "word"} ×{BONUS[p]})</span>'
             for p, (short, name, colour, text) in PREMIUM_STYLE.items()]
    names = {
        "new": ("new", "A", "placed in this move"),
        "word": ("tile word", "A", "part of this move's words"),
        "misread": ("tile misread", "A", "read differently, old tile kept"),
        "ghost": ("ghost", "A", "read in the photo, not counted"),
        "unsure": ("tile unsure", "A", "network unsure (hover for %)"),
        "blank": ("blank", "A", "blank, with the letter its player gave it"),
    }
    items += [f'<span><span class="chip {cls}">{letter}</span>{text}</span>'
              for cls, letter, text in (names[s] for s in states)]
    return f'<div class="legend">{"".join(items)}</div>'


VERDICTS = {True: ("yes", "allowed", "sjp.pl allows it in word games"),
            False: ("no", "not allowed", "sjp.pl does not allow it in word games"),
            None: ("unknown", "unchecked", "no answer from sjp.pl, or too many blanks")}


def word_card(word, allowed=None):
    """How one word's points add up: every tile's value, the premium squares it used, the total;
    and whether the dictionary allows the word (`allowed`: True, False or None for unchecked)."""
    tiles, parts = [], []
    for l in word.letters:
        face = ("new" if l.new else "old") + (" blank" if l.symbol.islower() else "")
        pts = f"{l.value}×{BONUS[l.premium]}" if l.premium in LETTER_BONUS else str(l.value)
        under = tag(l.premium, "tag") if l.premium else ("" if l.new else '<span class="tag plain">on board</span>')
        tiles.append(f'<div class="t"><div class="face {face}">{html.escape(l.symbol.upper())}<sub>{l.value}</sub></div>'
                     f'<div class="pts">{pts}</div>{under}</div>')
        parts.append(pts)
    letters_total = sum(l.points for l in word.letters)
    text = f"{' + '.join(parts)} = {letters_total}"
    word_premiums = [PREMIUM_STYLE[l.premium][1] for l in word.letters if l.premium in WORD_BONUS]
    if word_premiums:
        text += f", × {word.multiplier} ({' and '.join(word_premiums)}) = {word.score}"
    direction = "across" if word.across else "down"
    cls, verdict, why = VERDICTS[allowed]
    text_html = "".join(f'<span class="bl" title="blank">{html.escape(ch.upper())}</span>' if ch.islower()
                        else html.escape(ch) for ch in word.text)
    return (f'<div class="card"><div class="title"><span class="word">{text_html}</span>'
            f'<span class="where">{word.start} {direction}</span>'
            f'<span class="verdict {cls}" title="{why}">{verdict}</span><span class="score">{word.score}</span></div>'
            f'<div class="tiles">{"".join(tiles)}</div><div class="sum">{text}</div></div>')


def score_html(player, move, verdict=None):
    """`verdict`: {word text: allowed} from the dictionary."""
    cards = "".join(word_card(w, (verdict or {}).get(w.text)) for w in move.words)
    bonus = f" + {BINGO} for playing all {RACK} tiles" if move.bingo else ""
    parts = " + ".join(str(w.score) for w in move.words) + bonus
    sum_ = f"{parts} = " if len(move.words) > 1 or bonus else ""
    return (cards + f'<div class="total"><span>{html.escape(player)} scores {sum_}</span>'
            f"<b>{move.score}</b></div>")


def avatar(player, colour, cls="avatar"):
    return f'<div class="{cls}" style="--c:{colour}">{html.escape(player[:1].upper())}</div>'


def players_html(players, colours, scores, before, played):
    """One card per player: total after the move, the points just scored, who played the move."""
    leader = max(scores.values())
    cards = []
    for p in players:
        gained = scores[p] - before[p]
        delta = f'<span class="delta">+{gained}</span>' if gained else ""
        state = "played" if p == played else ""
        if leader and scores[p] == leader and list(scores.values()).count(leader) == 1:
            state = (state + "<br>" if state else "") + "&#9733; leading"
        cards.append(f'<div class="player{" active" if p == played else ""}" style="--c:{colours[p]}">'
                     f'{avatar(p, colours[p])}<div style="min-width:0"><div class="name">{html.escape(p)}</div>'
                     f'<div class="score">{scores[p]}{delta}</div></div><div class="state">{state}</div></div>')
    return f'<div class="players">{"".join(cards)}</div>'


def describe_words(move, verdict=None):
    """The move's words with their points; a word the dictionary doesn't allow is marked ✗."""
    words = ", ".join(f"{w.text}{' ✗' if (verdict or {}).get(w.text) is False else ''} {w.score}" for w in move.words)
    return words + (f", +{BINGO} for all {RACK} tiles" if move.bingo else "")


# --- photo sources ----------------------------------------------------------

def photo_folders():
    folders = []
    for root in (PHOTOS_ROOT, CAMERA_ROOT):
        if root.is_dir():
            folders += [root, *sorted(p for p in root.rglob("*") if p.is_dir())]
    return [f for f in folders if any(p.suffix.lower() in IMAGE_EXTS for p in f.iterdir())]


def live_folder():
    """The clock's newest game: the last folder (by name, which is its start time) with a record."""
    games = [p for p in CAMERA_ROOT.iterdir() if (p / RECORD).is_file()] if CAMERA_ROOT.is_dir() else []
    return max(games, key=lambda p: p.name, default=None)


def live_state():
    folder = live_folder()
    record = load_record(folder) if folder else None
    return str(folder), len(record["moves"]) if record else 0, bool(record and record.get("end"))


@st.fragment(run_every=LIVE_CHECK)
def follow():
    """Rerun the app when the clock adds a move, ends the game or starts a new one."""
    if live_state() != st.session_state.get("live_seen"):
        st.rerun(scope="app")


def choose_photos(allow_camera):
    """([(name, bytes)], the clock's record or None) picked in the sidebar."""
    sidebar = st.sidebar
    sidebar.subheader("Photos", divider="gray")
    sources = {"Folder": ":material/folder:", "Upload": ":material/upload:"}
    if allow_camera:
        sources["Camera"] = ":material/photo_camera:"
    source = sidebar.segmented_control("Photos from", list(sources), default="Folder", required=True,
                                       format_func=lambda s: f"{sources[s]} {s}", key="source", width="stretch",
                                       label_visibility="collapsed")
    if source not in sources:                      # Camera was picked, then the view changed
        source = "Folder"
    if source == "Folder":
        if sidebar.toggle("Follow the clock's game", value=st.query_params.get("game") == "live", key="live",
                          help=f"Show the newest game the clock is taking photos of (in {CAMERA_ROOT}/) "
                               "and its newest move, updated after every move."):
            return live_photos()
        folders = photo_folders()
        if not folders:
            sidebar.warning(f"No photos under {PHOTOS_ROOT}/ or {CAMERA_ROOT}/")
            return [], None
        default = folders.index(DEFAULT_FOLDER) if DEFAULT_FOLDER in folders else 0
        folder = sidebar.selectbox("Folder", folders, index=default, format_func=str)
        record = load_record(folder)
        if record:
            paths = [folder / m["photo"] for m in record["moves"] if (folder / m["photo"]).is_file()]
            sidebar.caption(f"{len(paths)} photos, in the order the clock took them "
                            "(press R to load photos taken since)")
        else:
            paths = sorted((p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS), key=natural_key)
            sidebar.caption(f"{len(paths)} photos, in name order (2 before 10)")
        return [(p.name, p.read_bytes()) for p in paths], record
    if source == "Upload":
        files = sidebar.file_uploader("Photos", type=[e[1:] for e in IMAGE_EXTS], accept_multiple_files=True,
                                      help="Photos of the board after each move; they are sorted by name.")
        return sorted(((f.name, f.getvalue()) for f in files or []), key=lambda f: natural_key(Path(f[0]))), None
    shot = st.camera_input("Take a photo of the board")
    return ([("camera.jpg", shot.getvalue())] if shot else []), None


def live_photos():
    """choose_photos for the clock's newest game; jumps to its newest move when one comes."""
    state = live_state()
    if state != st.session_state.get("live_seen"):
        st.session_state["live_seen"] = state
        st.session_state["jump_to"] = state[1] - 1
    with st.sidebar:                               # after live_seen is set, or it would rerun at once
        follow()
    folder = live_folder()
    if folder is None:
        st.sidebar.warning(f"No game from the clock in {CAMERA_ROOT}/ yet")
        return [], None
    record = load_record(folder)
    paths = [folder / m["photo"] for m in record["moves"] if (folder / m["photo"]).is_file()]
    st.sidebar.caption(f"{folder.name}: {len(paths)} photos so far; updates by itself after every move")
    return [(p.name, p.read_bytes()) for p in paths], record


def jump(key):
    """Show the step that live_photos asked for (the newest), once."""
    if "jump_to" in st.session_state:
        st.session_state[key] = max(st.session_state.pop("jump_to"), 0)


def choose_players(record=None):
    sidebar = st.sidebar
    sidebar.subheader("Players", divider="gray")
    if record:
        sidebar.caption("From the clock's record, which also says who played each photo: "
                        + ", ".join(record["players"]))
        return list(record["players"])
    n = sidebar.segmented_control("Number of players", [2, 3, 4], default=2, required=True, key="n_players")
    players = []
    for i in range(n):
        name = sidebar.text_input(f"Player {i + 1}", f"Player {i + 1}", key=f"player_{i}",
                                  help="In playing order: player 1 makes the first move.").strip()
        name = name or f"Player {i + 1}"
        while name in players:                     # scores are kept by name
            name += "'"
        players.append(name)
    return players


# --- views ------------------------------------------------------------------

def stepper(labels, key, default=0):
    """A slider over `labels` with buttons (and arrow keys) for the first, previous, next and last
    step; returns the index."""
    n = len(labels)
    if n == 1:
        return 0
    if st.session_state.get(key, n) >= n:          # first run, or fewer photos than before
        st.session_state[key] = min(default, n - 1)

    def go(i):
        st.session_state[key] = min(max(i, 0), n - 1)

    def button(icon, i, disabled, help, shortcut):
        st.button("", icon=icon, key=f"{key}_{shortcut}", on_click=go, args=(i,), disabled=disabled, help=help,
                  shortcut=shortcut)

    k = st.session_state[key]
    with st.container(horizontal=True, vertical_alignment="center"):
        button(":material/first_page:", 0, k == 0, "First", "Home")
        button(":material/chevron_left:", k - 1, k == 0, "One step back", "Left")
        k = st.select_slider(key, range(n), key=key, format_func=lambda i: labels[i], label_visibility="collapsed",
                             width="stretch")
        button(":material/chevron_right:", k + 1, k == n - 1, "One step forward", "Right")
        button(":material/last_page:", n - 1, k == n - 1, "Last", "End")
    return k


def photos_view(photos, reading):
    jump("photo")
    k = stepper([name for name, _ in photos], "photo")
    name, data = photos[k]
    with st.spinner("Reading the board..."):
        result = analyse(name, data, reading)
    if result is None:
        st.error(f"Can't open {name}", icon=":material/broken_image:")
        return
    labels, prob, conf = result["labels"], result["prob"], result["conf"]
    labels, ignored = drop_isolated(labels)
    tiles = int((labels != EMPTY).sum())
    unsure = [(f"{ROW_NAMES[r]}{c + 1}", labels[r, c], prob[r, c])
              for r in range(CELLS) for c in range(CELLS) if labels[r, c] != EMPTY and prob[r, c] < UNSURE]

    stats = st.columns(3)
    stats[0].metric("Tiles read", tiles, border=True, help=f"In {name}")
    stats[1].metric("Unsure tiles", len(unsure), border=True, help=f"Tiles read with less than {UNSURE:.0%} certainty")
    stats[2].metric("Weakest corner", f"{min(conf):.2f}", border=True,
                    help="Lowest confidence of the 4 detected grid corners (1 = sure). All four: "
                         + ", ".join(f"{i + 1}: {c:.2f}" for i, c in enumerate(conf)))

    board_col, side_col = st.columns([11, 9], gap="large")
    with board_col:
        st.html(board_html(labels, prob=prob) + legend_html("unsure"))
    with side_col:
        photo_tab, top_tab = st.tabs([":material/photo: Photo", ":material/grid_on: Top-down view"])
        photo_tab.image(result["photo"], caption="Detected corners (with confidence) and the grid", width="stretch")
        top_tab.image(result["board"], caption="Rectified board with the read tiles (red = unsure)", width="stretch")
        if unsure:
            st.markdown(f"**Unsure tiles** (below {UNSURE:.0%})")
            st.html('<div class="chips">' + "".join(f"<span><b>{html.escape(s)}</b> at {cell} · {p:.0%}</span>"
                                                    for cell, s, p in unsure) + "</div>")
        if ignored:
            st.caption("Ignored tiles apart from the others (a tile can't stand alone, so they are misreads; "
                       "the top-down view still shows them): " + ", ".join(ignored))
        with st.expander("Board as text", icon=":material/notes:"):
            st.code("\n".join(" ".join(row) for row in labels), language=None)


def play_game(photos, reading, players, record=None):
    """One step per photo: who played, the move (or why it was refused), board and scores after it.
    With the clock's record, each photo's player comes from it; otherwise players take turns."""
    forced = st.session_state.setdefault("forced", set())     # photos accepted despite a refused move
    recorded = {m["photo"]: m for m in record["moves"]} if record else {}
    # Moves the clock accepted start out accepted here, once, so they can still be undone.
    applied = st.session_state.setdefault("record_forced", set())
    game, steps = Game(players), []
    progress = st.progress(0.0, "Reading the photos...")
    for i, (name, data) in enumerate(photos):
        result = analyse(name, data, reading)
        progress.progress((i + 1) / len(photos), f"Reading {name}...")
        key = hashlib.md5(data).hexdigest()
        if name in recorded:
            game.turn = players.index(recorded[name]["player"])
            if recorded[name]["forced"] and key not in applied:
                applied.add(key)
                forced.add(key)
        # Without the clock's record, a turn without new tiles may be a pause or an exchange.
        kind = ("Exchange" if recorded[name].get("exchange") else "Pause") if name in recorded else "Pass / exchange"
        step = {"name": name, "key": key, "result": result, "player": game.player, "move": None, "error": None,
                "kind": kind,
                "forced": None, "loss": False, "challenged": False, "undone": False, "misread": [], "ignored": []}
        if result is None:
            step["error"] = "can't open the photo"
        elif recorded.get(name, {}).get("undone"):    # taken back on the clock: a misread photo, or time ran out
            step["undone"] = True
            step["error"] = "taken back on the clock, not counted"
        else:
            exchange = recorded.get(name, {}).get("exchange", False)
            try:
                game.play(result["labels"], exchange=exchange)
            except MoveError as e:
                step["error"] = str(e)
                if key in forced:
                    step["error"], step["forced"] = None, str(e)
                    game.play(result["labels"], force=True, exchange=exchange)
                elif recorded.get(name, {}).get("loss"):     # the players counted it as a loss on the clock
                    step["loss"] = True
                    game.lose()
            step["ignored"] = list(game.ignored)
            if not step["error"]:
                step["move"] = game.history[-1][1]
                step["misread"] = list(game.misread)
                letters = recorded.get(name, {}).get("blanks")
                if letters and step["move"] is not None:     # the letters the player gave the blanks on the clock
                    try:
                        step["move"] = game.define({cell_of(cell): letter for cell, letter in letters.items()})
                    except ValueError:
                        pass                # this photo was read differently: the blanks stay without letters
                # The next player challenged it on the clock and a word was not allowed: taken back as a loss.
                if step["move"] is not None and recorded.get(name, {}).get("challenged"):
                    game.take_back()
                    step["loss"] = step["challenged"] = True
        step["board"], step["scores"] = game.board.copy(), dict(game.scores)
        steps.append(step)
    progress.empty()
    words = [w.text for s in steps if s["move"] for w in s["move"].words]
    with st.spinner("Checking the words on sjp.pl..."):
        verdict = dictionary().check(words) if words else {}
    for s in steps:
        s["verdict"] = {w.text: verdict[w.text] for w in s["move"].words} if s["move"] else {}
    return steps


def game_over(end, scores):
    """The clock's end of the game: why, and the final scores after the tiles left on the racks."""
    left = end["left"]
    final = final_scores(scores, left, end["player"] if end["reason"] == OUT else None)
    best = max(final.values())
    rows = []
    for p, total in sorted(final.items(), key=lambda item: -item[1]):
        change = total - scores[p]
        rows.append(f"{'★ ' if total == best else ''}**{p}** {total}"
                    + (f" ({'+' if change > 0 else '−'}{abs(change)} for the racks)" if change else ""))
    st.success(f"**Game over:** {end_text(end['reason'], end['player'])}.  \n" + "  ·  ".join(rows),
               icon=":material/flag:")


def move_panel(step, k, steps, colours):
    """Who played the move and how it was scored, or why it was refused."""
    move, player = step["move"], step["player"]
    if step["undone"]:
        pill = '<span class="pill pass">Taken back</span>'
    elif step["challenged"]:
        pill = '<span class="pill bad">Loss · challenged</span>'
    elif step["loss"]:
        pill = '<span class="pill bad">Loss</span>'
    elif step["error"]:
        pill = '<span class="pill bad">Not counted</span>'
    elif step["forced"]:
        pill = '<span class="pill warn">Accepted for 0</span>'
    elif move is None:
        pill = f'<span class="pill pass">{step["kind"]}</span>'
    else:
        pill = f'<span class="pill ok">+{move.score} points</span>'
    st.html(f'<div class="move-head">{avatar(player, colours[player], "avatar sm")}<div>'
            f'<div class="kicker">Move {k + 1} of {len(steps)} <span class="file">· {html.escape(step["name"])}</span></div>'
            f'<div class="who">{html.escape(player)}</div></div>{pill}</div>')

    forced = st.session_state["forced"]
    if step["undone"]:
        st.info(f"**Taken back on the clock:** this photo was misread (a letter read as a blank) and {player} took a "
                "new one, or their time ran out before the move was finished. It doesn't count.",
                icon=":material/undo:")
    elif step["error"]:
        then = (f"The players counted it as a loss: {player} took the tiles back for 0 points and the turn "
                "moved on." if step["loss"] else f"The turn stays with {player}.")
        st.error(f"**This board can't be a legal move:** {step['error']}.\n\n{then} "
                 "Tiles read in the photo but not counted have a dashed red frame on the board.",
                 icon=":material/block:")
        if st.button("Accept this board anyway (0 points)", type="primary", icon=":material/check:",
                     help="Put its tiles on the board for no points, so the rest of the game still counts."):
            forced.add(step["key"])
            st.rerun()
    elif step["forced"]:
        st.warning(f"Accepted anyway for 0 points. It was refused because: {step['forced']}.",
                   icon=":material/warning:")
        if st.button("Undo accepting this board", icon=":material/undo:"):
            forced.discard(step["key"])
            st.rerun()
    elif move is None:
        what = {"Exchange": "an exchange (marked on the clock)", "Pause": "a pause"}.get(step["kind"], "a pass or an exchange")
        st.info(f"No new tiles on the board: {what}. The turn moves on.", icon=":material/skip_next:")
    elif step["challenged"]:
        wrong = [w for w, allowed in step["verdict"].items() if allowed is False]
        st.error(f"**Challenged on the clock:** {', '.join(wrong) or 'a word'} not allowed, so the move was taken "
                 f"back as a loss: {player} took the tiles off the board for 0 points (PFS 4.8.1). "
                 "Its tiles have a dashed red frame on the board.", icon=":material/gavel:")
        st.html(score_html(player, move, step["verdict"]))
    else:
        wrong = [w for w, allowed in step["verdict"].items() if allowed is False]
        if wrong:
            st.warning(f"**Not allowed in word games:** {', '.join(wrong)}. The move stands unless the next player "
                       "challenges it before ending their turn (PFS 4.7).", icon=":material/spellcheck:")
        st.html(score_html(player, move, step["verdict"]))
    if step["misread"]:
        st.warning("These old tiles were read differently in this photo; the game kept the old ones: "
                   + ", ".join(step["misread"]), icon=":material/visibility:")
    if step["ignored"]:
        st.caption("Ignored tiles apart from the others on the board (a tile can't stand alone, so they are "
                   "misreads): " + ", ".join(step["ignored"]))


def moves_table(steps, players, k):
    """All moves with the running totals; the current one highlighted. Picking a row jumps to it."""
    rows = []
    for i, s in enumerate(steps):
        m = s["move"]
        status = ("↩️ taken back" if s["undone"] else "⛔ challenged" if s["challenged"] else "⛔ loss" if s["loss"] else "⛔ not counted" if s["error"] else "⚠️ accepted for 0" if s["forced"]
                  else "✅ scored" if m else f"⏭️ {s['kind'].lower()}")
        words = (s["error"] if s["error"] else s["forced"] if s["forced"] else describe_words(m, s["verdict"]) if m else "")
        rows.append({"#": i + 1, "Player": s["player"], "Status": status, "Words": words,
                     "Points": m.score if m and not s["challenged"] else 0, **{p: s["scores"][p] for p in players}, "Photo": s["name"]})
    table = pd.DataFrame(rows).style.apply(
        lambda row: ["background-color: #fff1c2" if row.name == k else ""] * len(row), axis=1)
    st.dataframe(table, hide_index=True, width="stretch", height=35 * (min(len(rows), 20) + 1) + 3,
                 key="moves_table", on_select="rerun",
                 selection_mode="single-row", column_config={
                     "#": st.column_config.NumberColumn(width=40),
                     "Words": st.column_config.TextColumn(width="large"),
                     "Points": st.column_config.NumberColumn(format="%d"),
                 })


def jump_to_picked_row():
    """A row picked in the moves table moves the stepper there (once per pick)."""
    picked = st.session_state.get("moves_table")
    rows = list(picked.selection.rows) if picked else []
    if rows and rows != st.session_state.get("moves_table_applied"):
        st.session_state["move"] = rows[0]
    st.session_state["moves_table_applied"] = rows


def game_view(photos, reading, players, record=None):
    colours = {p: PLAYER_COLOURS[i % len(PLAYER_COLOURS)] for i, p in enumerate(players)}
    steps = play_game(photos, reading, players, record)

    jump_to_picked_row()
    jump("move")
    scores = st.empty()                            # filled once the stepper says which move is shown
    k = stepper([f"Move {i + 1} · {s['name']}" for i, s in enumerate(steps)], "move")
    step = steps[k]
    before = steps[k - 1]["scores"] if k else {p: 0 for p in players}
    played = step["player"] if step["move"] and not step["challenged"] else None
    scores.html(players_html(players, colours, step["scores"], before, played))
    end = record.get("end") if record else None
    if end and k == len(steps) - 1:
        game_over(end, step["scores"])
    move = step["move"]

    board_col, score_col = st.columns([11, 9], gap="large")
    with score_col:
        move_panel(step, k, steps, colours)
    with board_col:
        board_tab, photo_tab, top_tab = st.tabs([":material/grid_view: Board", ":material/photo: Photo",
                                                 ":material/grid_on: Top-down view"])
        shown = move and not step["challenged"]       # a challenged move's tiles are off the board again
        new = {(r, c) for r, c, _ in move.tiles} if shown else set()
        words = {l.cell for w in move.words for l in w.letters} if shown else set()
        misread = {(ROW_NAMES.index(m[0]), int(m[1:]) - 1) for m in step["misread"]}
        ghosts = {}
        if (step["error"] or step["challenged"]) and step["result"] is not None:
            labels = step["result"]["labels"]
            ignored = {(ROW_NAMES.index(m[0]), int(m[1:]) - 1) for m in step["ignored"]}
            ghosts = {(r, c): labels[r, c] for r, c in zip(*np.nonzero((labels != EMPTY) & (step["board"] == EMPTY)))
                      if (r, c) not in ignored}
        blank = np.char.islower(step["board"].astype(str)).any()
        states = [s for s, cells in (("new", new), ("word", words - new), ("misread", misread), ("ghost", ghosts),
                                     ("blank", blank)) if cells]
        board_tab.html(board_html(step["board"], new=new, words=words, misread=misread, ghosts=ghosts)
                       + legend_html(*states))
        if step["result"] is None:
            photo_tab.error(f"Can't open {step['name']}")
        else:
            photo_tab.image(step["result"]["photo"], caption="Detected corners and the grid", width="stretch")
            top_tab.image(step["result"]["board"], caption="Rectified board with the read tiles (red = unsure)",
                          width="stretch")

    st.subheader("All moves", divider="gray")
    st.caption("Click a row's checkbox to jump to that move.")
    moves_table(steps, players, k)


def main():
    st.set_page_config(page_title="SCRABBLE", page_icon=":material/grid_view:", layout="wide")
    st.html(CSS)
    brand = "".join(f"<span>{ch}<sub>{VALUES[ch]}</sub></span>" for ch in "SCRABBLE")
    st.sidebar.html(f'<div class="brand">{brand}</div><div class="tagline">Live game analysis from photos</div>')
    views = {GAME: ":material/scoreboard:", PHOTO: ":material/photo_camera:"}
    view = st.sidebar.segmented_control("View", list(views), default=GAME, required=True, key="view",
                                        format_func=lambda v: f"{views[v]} {v}", width="stretch")

    corner_models = sorted(Path("models").glob("corners*.pt"))
    if not corner_models:
        st.error("**Corner model missing.** Train it first:\n\n```\npython -m scrabble.corners train\n```",
                 icon=":material/error:")
        return
    photos, record = choose_photos(allow_camera=view == PHOTO)
    players = choose_players(record) if view == GAME else None
    with st.sidebar.expander("Settings", icon=":material/tune:"):
        names = [p.name for p in corner_models]
        default = names.index(DEFAULT_CORNER_MODEL) if DEFAULT_CORNER_MODEL in names else 0
        corner_path = st.selectbox("Corner model", corner_models, index=default, format_func=lambda p: p.name,
                                   help="Network that finds the 4 grid corners (models/corners*.pt).")
        fit_grid = st.toggle("Fit the grid to the board lines", value=True,
                             help="Move the grid found from the corners onto the board's printed lines, so that "
                                  "corners a few pixels off don't shift the cells near the edges.")
    reading = (str(corner_path), fit_grid)
    st.sidebar.caption("Keyboard: ← → one step, Home / End first and last.")

    if not photos and st.session_state.get("live") and record:
        st.info(f"**Waiting for the first move** of {', '.join(record['players'])}: press the clock after it.",
                icon=":material/hourglass_empty:")
        return
    if not photos:
        st.info("**No photos yet.** Pick a folder or upload photos in the sidebar"
                + (" (or take one with the camera)." if view == PHOTO else ": one photo of the board after "
                   "each move, sorted by name."), icon=":material/arrow_back:")
        return
    if view == PHOTO:
        photos_view(photos, reading)
    else:
        game_view(photos, reading, players, record)


main()
