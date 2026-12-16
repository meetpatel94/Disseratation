"""Content safety filter for user-visible text.

The Sign Language Studio shows user-authored sentences, their translations,
word/sentence suggestions and the shared backend recognition state.  Connect
room chat and display names are user-authored as well.  This module makes sure
inappropriate words and abusive/threatening sentences are neither displayed nor
sent to a translation provider.

Design
------
* A compact, multilingual blocklist (English, romanized Hindi/Gujarati, plus
  Devanagari and Gujarati script forms) is checked locally: no cloud moderation
  API, no extra dependency, so it works offline and inside the Vercel demo.
* Matching is obfuscation tolerant: leetspeak (``sh1t``, ``b!tch``), separated
  characters (``f.u.c.k``, ``f u c k``), wildcard stars (``f*ck``), stretched
  spellings (``fuuuck``) and simple inflections (``fucking``, ``bitches``) are
  all detected, while ordinary words that merely contain the letters
  (``class``, ``hello``, ``assess``, ``cocktail``, ``shell``) are untouched.
* ``analyze()`` returns both a boolean decision and a masked copy of the text
  where every detected span is replaced with asterisks.  The Studio uses the
  masked copy so the bad word is never rendered, and the API refuses to
  translate/relay flagged text at all.
* The same blocklist is injected into the browser (``base.html``) so the
  client-side filter in ``static/js/global/content_safety.js`` behaves like the
  server.  The server always repeats the check for API safety.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

# Human-readable notices shared by the API and the browser UI.
CONTENT_BLOCKED_MESSAGE = (
    "This message contains inappropriate language and is not displayed."
)
FILTERED_PLACEHOLDER_MESSAGE = (
    "This sentence contains filtered language and is not displayed."
)

# Leetspeak / symbol substitutions used to hide profanity.
_LEET_MAP = {
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "6": "g",
    "7": "t",
    "8": "b",
    "9": "g",
    "@": "a",
    "$": "s",
    "!": "i",
    "|": "i",
}

# Ordinary words that would otherwise collide with a blocked stem through
# suffix/inflection matching (e.g. "spicy" from the slur "spic").
ALLOWED_WORDS: Tuple[str, ...] = (
    "spice", "spices", "spiced", "spicy", "spicier", "spiciest",
)

# Suffixes allowed after a blocked stem, e.g. "fuck" -> "fucking"/"fucked".
_ALLOWED_SUFFIXES = (
    "s",
    "es",
    "ed",
    "d",
    "ing",
    "in",
    "er",
    "ers",
    "y",
    "ly",
    "z",
)

# Three or more asterisks are the masking placeholder emitted by this module;
# seeing one means the text already carried filtered content.
_MASKED_PLACEHOLDER_RE = re.compile(r"\*{3,}")

# How many extra repeated characters a stretched spelling may add.
_MAX_STRETCH = 8

# ---------------------------------------------------------------------------
# Blocklist
# ---------------------------------------------------------------------------
# English profanity, slurs, insults and adult/abusive terms.
BLOCKED_WORDS: Tuple[str, ...] = (
    # profanity / slurs
    "ass", "asshole", "assholes", "arse", "arsehole", "arseholes",
    "bastard", "bastards", "bitch", "bitchy", "bitching", "blowjob",
    "bollocks", "boner", "boob", "boobs", "bullshit", "chink", "clit",
    "clitoris", "cock", "cocks", "cockhead", "coon", "crap", "crappy",
    "cum", "cunt", "cunts",
    "damn", "damned", "dammit", "damnit", "dick", "dickhead", "dicks",
    "dildo", "douche", "douchebag", "dumb", "dumber", "dumbest", "dumbass",
    "fag", "fags", "faggot", "faggots", "fuck", "fucker", "fuckers",
    "fuckface", "fucking", "fuckin",
    "goddamn", "gook",
    "hell", "hoe", "horny",
    "idiot", "idiots", "idiotic",
    "jackass", "jerk", "jizz",
    "kike", "kill",
    "lesbo", "loser", "losers",
    "milf", "molest", "moron", "morons", "moronic",
    "motherfucker", "motherfuckers", "motherfucking",
    "nigga", "niggas", "nigger", "niggers", "nude", "nudes", "nutsack",
    "orgasm", "penis", "piss", "pissed", "pissing", "porn", "porno",
    "pornography", "prick", "pricks", "pussy", "pussies",
    "rape", "raped", "rapes", "raping", "rapist", "rapists",
    "retard", "retards", "retarded", "scrotum", "sex", "sexy", "sexual",
    "sexually", "shit", "shite", "shits", "shitty", "shitting", "slut",
    "sluts", "slutty", "smartass", "sonofabitch", "spic", "sperm", "suck",
    "tard", "testicle", "testicles", "tit", "tits", "titty", "titties",
    "titjob", "tosser", "tranny", "twat", "ugly", "uglier", "ugliest",
    "vagina", "vulva", "wank", "wanker", "whore", "whores", "whoring",
    "wtf",
    # romanized Hindi / Gujarati abuse
    "bhadva", "bhadve", "bhadwa", "bhadwe", "bhosad", "bhosadi", "bhosadike",
    "bhosda", "bhosd", "bhosdi", "bhosdika", "bhosdike", "bhosdiki",
    "bhosdiwala", "bhosdiwale", "behenchod", "behenchode", "behnchod",
    "bhenchod", "bhenchode", "bhenchood", "bsdk",
    "chodu", "chod", "choot", "chudai", "chut", "chutiya", "chutiyaa",
    "chutiyapa", "chutiyagiri", "chutiye", "chutya", "chutye",
    "gand", "gaand", "gandu", "gaandu",
    "harami", "haramkhor", "haramzada", "haramzade",
    "jhaat", "jhat", "jhatu",
    "kameena", "kameene", "kamina", "kamine", "kutiya",
    "lauda", "laude", "lawda", "lawde", "loda", "lode", "lodu",
    "lund", "laund",
    "madarchod", "madarchood", "maderchod", "madrchod",
    "randi", "randiyon",
    "tatta", "tatte", "tatti",
    # Devanagari script
    "मादरचोद", "मादरचोड", "भोसड़ीके", "भोसडीके", "भोसड़ी", "भोसडी",
    "भोसड़ा", "भोसडा", "भोसड़", "भोसड", "चूतिया", "चुतिया", "चूतिये",
    "चुतिये", "चूतियों", "चूत", "चुत", "बहनचोद", "बेहनचोद", "भेनचोद",
    "बहनचोड", "गांडू", "गांडु", "गांड", "गान्डू", "गान्डु", "लौड़ा",
    "लौडा", "लोड़ा", "लोडा", "लंड", "लौंड", "लौड़े", "लौडे", "रंडी",
    "रांडी", "रंडियों", "भड़वा", "भडवा", "भड़वे", "भडवे", "हरामी",
    "हरामखोर", "हरामज़ादा", "हरामजादा", "कमीना", "कमीने", "कमीनी",
    "कुतिया", "छिनाल", "छिनार", "रांड", "झाटू", "झाट", "झांट", "तत्ते",
    "तट्टे", "टट्टी", "लोडू", "लोदू",
    # Gujarati script
    "માદરચોદ", "માદરચોડ", "ભોસડીકે", "ભોસડી", "ભોસડો", "ભોસડા", "ભોસડ",
    "ચૂતિયા", "ચુતિયા", "ચૂતિયે", "ચુતિયે", "ચૂત", "બહેનચોદ", "બેનચોદ",
    "બહેનચોડ", "ગાંડુ", "ગાંડૂ", "ગાંડ", "ગાન્ડુ", "લોડો", "લોડું", "લોડા",
    "લંડ", "લોડે", "રંડી", "રાંડી", "રંડીઓ", "ભડવો", "ભડવા", "ભડવે",
    "ભડવી", "હરામી", "હરામખોર", "હરામજાદો", "હરામજાદા", "કમીનો",
    "કમીના", "કમીનાઓ", "કમીને", "કુતિયા", "કુતિયો", "છીનાલ", "ઝાટ",
    "ઝાટુ", "તત્તા", "તત્તે", "ટટ્ટી",
)

# Abusive / threatening phrases: a sentence that matches one of these is
# treated as a bad sentence even when no single blocked word appears in it.
BLOCKED_PHRASES: Tuple[str, ...] = (
    "kill yourself",
    "go kill yourself",
    "kys",
    "go die",
    "you should die",
    "hope you die",
    "die in hell",
    "burn in hell",
    "go to hell",
    "i will kill you",
    "i am going to kill you",
    "i will hurt you",
    "i will beat you",
    "i will slap you",
    "i will punch you",
    "i will stab you",
    "you are an idiot",
    "you are such an idiot",
    "you are so stupid",
    "you are stupid",
    "you are dumb",
    "you are ugly",
    "you are a loser",
    "you are useless",
    "you are worthless",
    "you are trash",
    "nobody loves you",
    "no one wants you",
    "i hate you",
    "shut up",
    "fuck off",
    "fuck you",
    "screw you",
    "son of a bitch",
    "teri maa ki",
    "teri maa ki chut",
    "maa ki chut",
    "gand mara",
    "gand marao",
    "chup kar",
    "chup raho",
    "chup re",
    "tujhe maar dunga",
    "tujhe mar dunga",
    "ja mar ja",
)


@dataclass(frozen=True)
class ContentAnalysis:
    """Result of analysing one piece of text for inappropriate content."""

    blocked: bool
    masked_text: str
    matches: Tuple[str, ...] = ()
    reason: str = ""

    @property
    def allowed(self) -> bool:
        return not self.blocked

    def to_dict(self) -> Dict[str, Any]:
        return {
            "blocked": self.blocked,
            "allowed": self.allowed,
            "masked_text": self.masked_text,
            "matches": list(self.matches),
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------
def _fold(value: str) -> str:
    """Casefold and resolve leetspeak (``sh1t`` -> ``shit``)."""
    out: List[str] = []
    for ch in str(value or "").casefold():
        out.append(_LEET_MAP.get(ch, ch))
    return "".join(out)


def _is_word_char(ch: str) -> bool:
    """Letters, digits and Unicode combining marks (Indic vowel signs etc.)."""
    if not ch:
        return False
    if ch in ("\u200c", "\u200d"):  # ZWNJ / ZWJ used in Indian language text
        return True
    if ch.isalnum():
        return True
    try:
        return unicodedata.category(ch) in ("Mn", "Mc")
    except Exception:  # pragma: no cover - defensive
        return False


def _split_words(text: str) -> List[Tuple[int, int, str]]:
    """Contiguous runs of word characters with their offsets."""
    words: List[Tuple[int, int, str]] = []
    index = 0
    length = len(text)
    while index < length:
        if not _is_word_char(text[index]):
            index += 1
            continue
        start = index
        while index < length and _is_word_char(text[index]):
            index += 1
        words.append((start, index, text[start:index]))
    return words


def _whitespace_chunks(text: str) -> List[Tuple[int, int]]:
    chunks: List[Tuple[int, int]] = []
    index = 0
    length = len(text)
    while index < length:
        while index < length and text[index].isspace():
            index += 1
        start = index
        while index < length and not text[index].isspace():
            index += 1
        if start < index:
            chunks.append((start, index))
    return chunks


def _trim_chunk(text: str, start: int, end: int) -> Tuple[int, int]:
    """Trim surrounding punctuation, keeping ``$``/``@`` (leetspeak letters)."""

    def keep(ch: str) -> bool:
        return _is_word_char(ch) or ch in ("$", "@")

    while start < end and not keep(text[start]):
        start += 1
    while end > start and not keep(text[end - 1]):
        end -= 1
    return start, end


def _chunk_candidate(text: str, start: int, end: int) -> str:
    """Build the obfuscation-normalised candidate for one whitespace chunk.

    Hyphens/dots/underscores are removed (``f.u.c.k`` -> ``fuck``), leetspeak
    symbols become their letters (``sh!t`` -> ``shit``) and ``*`` is kept as a
    wildcard (``f*ck``).
    """
    out: List[str] = []
    for ch in text[start:end]:
        if _is_word_char(ch) or ch == "*":
            out.append(ch)
            continue
        mapped = _LEET_MAP.get(ch)
        if mapped:
            out.append(mapped)
    return "".join(out)


def _stretch_pattern(word: str) -> re.Pattern:
    """Regex matching stretched spellings of ``word`` (``fuck`` -> ``f+u+c+k+``)."""
    return re.compile(
        "^" + "".join(re.escape(ch) + "+" for ch in word) + "$"
    )


class _Lexicon:
    """Pre-normalised blocklist indexes used for fast matching."""

    def __init__(
        self,
        words: Sequence[str],
        phrases: Sequence[str],
        allowed: Sequence[str] = (),
    ) -> None:
        self.allowed: Set[str] = set()
        for word in allowed:
            folded = _fold(str(word or "").strip())
            if folded:
                self.allowed.add(folded)
        self.words: Set[str] = set()
        for word in words:
            folded = _fold(str(word or "").strip())
            if folded and folded not in self.allowed:
                self.words.add(folded)

        # Indexes for obfuscation handling.
        self.by_length: Dict[int, Tuple[str, ...]] = {}
        self.by_first: Dict[str, List[str]] = {}
        self.patterns: Dict[str, re.Pattern] = {}
        self.char_sets: Dict[str, frozenset] = {}
        grouped: Dict[int, List[str]] = {}
        for word in self.words:
            grouped.setdefault(len(word), []).append(word)
            self.by_first.setdefault(word[0], []).append(word)
            self.patterns[word] = _stretch_pattern(word)
            self.char_sets[word] = frozenset(word)
        self.by_length = {length: tuple(items) for length, items in grouped.items()}

        self.phrases_by_length: Dict[int, Set[Tuple[str, ...]]] = {}
        for phrase in phrases:
            tokens = tuple(
                folded
                for folded in (
                    _fold(word) for _, _, word in _split_words(str(phrase or ""))
                )
                if folded
            )
            if not tokens:
                continue
            self.phrases_by_length.setdefault(len(tokens), set()).add(tokens)

    def _match_core(self, folded: str) -> str:
        if not folded:
            return ""
        if "*" in folded:
            for blocked in self.by_length.get(len(folded), ()):
                if all(c == "*" or c == b for c, b in zip(folded, blocked)):
                    return blocked
            return ""
        if folded in self.words:
            return folded
        # Stretched spellings ("fuuuck", "assss", "biiiitch").
        for blocked in self.by_first.get(folded[0], ()):
            if len(folded) < len(blocked) or len(folded) > len(blocked) + _MAX_STRETCH:
                continue
            if not set(folded) <= self.char_sets[blocked]:
                continue
            if self.patterns[blocked].match(folded):
                return blocked
        return ""

    def match(self, folded: str) -> str:
        """Return the blocked stem matched by ``folded`` (or an empty string)."""
        if folded in self.allowed:
            return ""
        matched = self._match_core(folded)
        if matched:
            return matched
        # Simple inflections: "bitches" -> "bitch", "killing" -> "kill".
        for suffix in _ALLOWED_SUFFIXES:
            if not folded.endswith(suffix):
                continue
            base = folded[: -len(suffix)]
            if len(base) < 3:
                continue
            matched = self._match_core(base)
            if matched:
                return matched
        return ""


def _merge_spans(spans: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    merged: List[Tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _mask_spans(text: str, spans: Iterable[Tuple[int, int]]) -> str:
    """Replace every non-whitespace character in the spans with ``*``."""
    merged = _merge_spans(spans)
    if not merged:
        return text
    chars = list(text)
    for start, end in merged:
        for index in range(max(0, start), min(len(chars), end)):
            if not chars[index].isspace():
                chars[index] = "*"
    return "".join(chars)


def _analyze(lexicon: _Lexicon, text: Any) -> ContentAnalysis:
    raw = str(text or "")
    if not raw.strip():
        return ContentAnalysis(False, raw, (), "")

    spans: List[Tuple[int, int]] = []
    matches: List[str] = []
    phrase_matched = False

    # 1. Abusive/threatening phrases ("kill yourself", "you are an idiot").
    words = _split_words(raw)
    folded_words = [_fold(word) for _, _, word in words]
    for size, phrases in lexicon.phrases_by_length.items():
        if size > len(folded_words):
            continue
        for index in range(0, len(folded_words) - size + 1):
            window = tuple(folded_words[index : index + size])
            if window in phrases:
                spans.append((words[index][0], words[index + size - 1][1]))
                matches.append(" ".join(window))
                phrase_matched = True

    # 2. Per-chunk obfuscation-aware word matching.
    chunk_info: List[Tuple[int, int, str, str]] = []
    for start, end in _whitespace_chunks(raw):
        trimmed_start, trimmed_end = _trim_chunk(raw, start, end)
        candidate = (
            _chunk_candidate(raw, trimmed_start, trimmed_end)
            if trimmed_start < trimmed_end
            else ""
        )
        folded = _fold(candidate)
        matched = lexicon.match(folded)
        chunk_info.append((trimmed_start, trimmed_end, candidate, matched))
        if matched:
            spans.append((trimmed_start, trimmed_end))
            matches.append(matched)

    # 3. Separated single letters: "f u c k" / "b h o s d i k e".
    single_run: List[Tuple[int, int, str, str]] = []

    def flush_run(run: List[Tuple[int, int, str, str]]) -> None:
        if len(run) < 4:
            return
        joined = "".join(item[2] for item in run)
        matched = lexicon.match(_fold(joined))
        if matched:
            spans.append((run[0][0], run[-1][1]))
            matches.append(matched)

    for info in chunk_info:
        _, _, candidate, matched = info
        is_single_letter = (
            not matched
            and len(candidate) == 1
            and _is_word_char(candidate)
            and not candidate.isdigit()
        )
        if is_single_letter:
            single_run.append(info)
            continue
        flush_run(single_run)
        single_run = []
    flush_run(single_run)

    masked = _mask_spans(raw, spans)
    blocked = bool(matches)
    reason = ""
    if phrase_matched:
        reason = "inappropriate phrase"
    elif matches:
        reason = "inappropriate word"
    if _MASKED_PLACEHOLDER_RE.search(raw):
        blocked = True
        reason = reason or "filtered placeholder"
    return ContentAnalysis(
        blocked=blocked,
        masked_text=masked,
        matches=tuple(dict.fromkeys(matches)),
        reason=reason,
    )


class ContentSafetyService:
    """Thread-safe singleton wrapping the blocklist."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialize()
            return cls._instance

    def _initialize(self) -> None:
        self.word_list = list(BLOCKED_WORDS)
        self.phrase_list = list(BLOCKED_PHRASES)
        self.allowed_words = list(ALLOWED_WORDS)
        self.lexicon = _Lexicon(self.word_list, self.phrase_list, self.allowed_words)

    def analyze(self, text: Any) -> ContentAnalysis:
        return _analyze(self.lexicon, text)

    def contains_bad_content(self, text: Any) -> bool:
        return self.analyze(text).blocked

    def is_allowed(self, text: Any) -> bool:
        return self.analyze(text).allowed

    def mask_text(self, text: Any) -> str:
        """Return ``text`` with every inappropriate span replaced by ``*``."""
        return self.analyze(text).masked_text

    def client_config(self) -> Dict[str, Any]:
        """JSON-serialisable policy injected into the browser template."""
        return {
            "words": list(self.word_list),
            "phrases": list(self.phrase_list),
            "allowed": list(self.allowed_words),
            "messages": {
                "blocked": CONTENT_BLOCKED_MESSAGE,
                "filtered": FILTERED_PLACEHOLDER_MESSAGE,
            },
        }


content_safety_service = ContentSafetyService()
