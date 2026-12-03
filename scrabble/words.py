"""Check played words against the dictionary of word games on sjp.pl.

Polish tournaments use the OSPS (Oficjalny Słownik Polskiego Scrabblisty, PFS 4.7.9); sjp.pl shows
for every word it knows whether it is allowed in word games ("dopuszczalne w grach"), so it is
the source here: https://sjp.pl/<word> lists each meaning with its own verdict, and a word is
allowed if any of them is (a page that is not found means the word is not in the dictionary).

Answers are kept in a cache file (WORDS_CACHE) so a word is fetched only once, and a game still
works when the site is slow or there is no connection: a word that got no answer is unchecked
(None), not wrong. A word with a blank ('?') is allowed if some letter in the blank's place makes
an allowed word (on the clock the player gives every blank its letter, PFS 4.2.1, and the word then
has that letter in lower case; '?' is left only where no letter was given); a word with more blanks
than MAX_BLANKS is left unchecked.

Usage:
  python -m scrabble.words WORD [...]
"""

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from scrabble.tiles import BLANK

URL = "https://sjp.pl/"
ALLOWED = ">dopuszczalne w grach"    # the verdict of one meaning ("niedopuszczalne" doesn't match)
LETTERS = "aąbcćdeęfghijklłmnńoóprsśtuwyzźż"
WORDS_CACHE = Path("dataset/words.json")
TIMEOUT = 5.0                       # seconds to wait for answers before calling a word unchecked
MAX_BLANKS = 1                      # one blank: 32 words to look up; two would be 1024


def sjp_lookup(word, timeout=TIMEOUT):
    """Whether sjp.pl allows `word` (lower case) in word games; raises OSError without an answer."""
    request = Request(URL + quote(word), headers={"User-Agent": "scrabble-word-check"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return ALLOWED in response.read().decode("utf-8", "replace")
    except HTTPError as e:
        if e.code == 404:           # not in the dictionary at all
            return False
        raise


def spellings(word):
    """The lower-case words `word` may stand for: one, or one per letter in place of a blank."""
    word = word.lower()
    if BLANK not in word:
        return [word]
    i = word.index(BLANK)
    return [w for letter in LETTERS for w in spellings(word[:i] + letter + word[i + 1:])]


class Dictionary:
    """Answers from sjp.pl, cached in `path` (None: in memory only). `lookup(word)` -> bool, or
    raises OSError; it runs in a thread pool, so several words are looked up at once."""

    def __init__(self, path=WORDS_CACHE, lookup=sjp_lookup, timeout=TIMEOUT):
        self.path, self.lookup, self.timeout = Path(path) if path else None, lookup, timeout
        self.lock = threading.RLock()  # a lookup already done calls `done` inside `start`
        self.cache = self.load()
        self.pending = {}           # word -> Future of a lookup still running
        self.pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="sjp")

    def load(self):
        try:
            return {str(k): bool(v) for k, v in json.loads(self.path.read_text()).items()}
        except (AttributeError, OSError, ValueError):
            return {}

    def save(self):
        """Write the cache, merged with what another process (the clock, the preview) wrote meanwhile."""
        if self.path is None:
            return
        with self.lock:
            cache = self.load() | self.cache
            self.cache = cache
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=0, sort_keys=True) + "\n")
        os.replace(tmp, self.path)

    def fetch(self, word):
        try:
            allowed = self.lookup(word)
        except OSError:
            return None
        with self.lock:
            self.cache[word] = allowed
        return allowed

    def start(self, words):
        """Futures of the lookups of `words` not in the cache yet (a word already being looked up is not asked twice)."""
        with self.lock:
            for word in words:
                if word not in self.cache and word not in self.pending:
                    future = self.pool.submit(self.fetch, word)
                    self.pending[word] = future
                    future.add_done_callback(lambda _, word=word: self.done(word))
            return [self.pending[w] for w in words if w in self.pending]

    def done(self, word):
        with self.lock:
            self.pending.pop(word, None)
            last = not self.pending
        if last:
            self.save()

    def prefetch(self, words):
        """Start looking up `words` in the background, so a later `check` finds them in the cache."""
        self.start([s for w in words if w.count(BLANK) <= MAX_BLANKS for s in spellings(w)])

    def check(self, words):
        """{word: True (allowed), False (not allowed) or None (unchecked)} for every word in `words`."""
        words = list(dict.fromkeys(words))
        options = {w: spellings(w) if w.count(BLANK) <= MAX_BLANKS else [] for w in words}
        futures = self.start([s for spelled in options.values() for s in spelled])
        if futures:
            wait(futures, timeout=self.timeout)
        with self.lock:
            answers = {w: [self.cache.get(s) for s in spelled] for w, spelled in options.items()}
        return {w: True if True in a else False if a and None not in a else None for w, a in answers.items()}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    for word, allowed in Dictionary().check(sys.argv[1:]).items():
        print(f"{word}: {'allowed' if allowed else 'not allowed' if allowed is False else 'unchecked'}")


if __name__ == "__main__":
    main()
