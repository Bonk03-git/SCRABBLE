import json

from scrabble.words import Dictionary, spellings


def test_spellings_put_every_letter_in_place_of_a_blank():
    assert spellings("KOT") == ["kot"]
    options = spellings("K?T")
    assert len(options) == 32 and "kot" in options and "kżt" in options


def test_check_answers_and_caches(tmp_path):
    asked = []

    def lookup(word):
        asked.append(word)
        if word == "offline":
            raise OSError("no connection")
        return word in {"kot", "kat"}

    path = tmp_path / "words.json"
    words = Dictionary(path, lookup)
    assert words.check(["KOT", "KOTX", "OFFLINE", "K?T", "X?Y", "??"]) == {
        "KOT": True, "KOTX": False, "OFFLINE": None, "K?T": True, "X?Y": False, "??": None}
    asked.clear()
    assert words.check(["KOT", "KOTX"]) == {"KOT": True, "KOTX": False} and asked == []
    words.pool.shutdown(wait=True)
    saved = json.loads(path.read_text())
    assert saved["kot"] is True and saved["kotx"] is False and "offline" not in saved   # no answer is not kept
    assert Dictionary(path, lookup).check(["KOT"]) == {"KOT": True} and asked == []
