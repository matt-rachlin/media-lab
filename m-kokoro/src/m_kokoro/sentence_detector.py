from __future__ import annotations

import re

MIN_SEGMENT_LENGTH = 10
MAX_SEGMENT_LENGTH = 250

ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "approx",
        "dept",
        "est",
        "vol",
        "gen",
        "gov",
        "sgt",
        "cpl",
        "pvt",
        "capt",
        "lt",
        "col",
        "maj",
        "cmdr",
        "adm",
        "rev",
        "inc",
        "ltd",
        "corp",
        "co",
    }
)

_URL_TLDS = frozenset(
    {
        "com",
        "org",
        "net",
        "edu",
        "gov",
        "io",
        "dev",
        "app",
        "co",
        "us",
        "uk",
        "de",
        "fr",
        "jp",
        "cn",
        "au",
        "ca",
        "info",
        "biz",
        "html",
        "htm",
        "php",
        "asp",
        "xml",
        "json",
    }
)

_SENTENCE_END = re.compile(r"([.!?])(\s+)")
_CLAUSE_BOUNDARY = re.compile(r"[,;:\u2014]\s+")


def _is_abbreviation(text: str, dot_pos: int) -> bool:
    if text[dot_pos] != ".":
        return False
    if dot_pos > 0 and text[dot_pos - 1] == ".":
        return True
    if dot_pos + 1 < len(text) and text[dot_pos + 1] == ".":
        return True
    start = dot_pos - 1
    while start >= 0 and text[start].isalpha():
        start -= 1
    word = text[start + 1 : dot_pos].lower()
    if word in ABBREVIATIONS:
        return True
    url_start = start
    while url_start >= 0 and not text[url_start].isspace():
        url_start -= 1
    url_token = text[url_start + 1 : dot_pos + 1].lower()
    return ("://" in url_token or url_token.startswith("www.")) and word in _URL_TLDS


def _split_long_segment(text: str) -> list[str]:
    if len(text) <= MAX_SEGMENT_LENGTH:
        return [text]

    results = []
    while len(text) > MAX_SEGMENT_LENGTH:
        search_region = text[:MAX_SEGMENT_LENGTH]
        matches = list(_CLAUSE_BOUNDARY.finditer(search_region))
        if matches:
            last_match = matches[-1]
            split_at = last_match.start() + 1
            results.append(text[:split_at].strip())
            text = text[last_match.end() :]
        else:
            results.append(text[:MAX_SEGMENT_LENGTH].strip())
            text = text[MAX_SEGMENT_LENGTH:].lstrip()
    if text.strip():
        results.append(text.strip())
    return results


def extract_sentences(text: str, *, force_flush: bool = False) -> tuple[list[str], str]:
    if not text:
        return [], ""
    if not text.strip():
        if force_flush:
            return [], ""
        return [], text

    sentences: list[str] = []
    remaining = text

    while True:
        match = _SENTENCE_END.search(remaining)
        if match is None:
            break

        end_pos = match.start()

        if _is_abbreviation(remaining, end_pos):
            search_start = match.end()
            found_non_abbrev = False
            while True:
                next_match = _SENTENCE_END.search(remaining, pos=search_start)
                if next_match is None:
                    break
                if not _is_abbreviation(remaining, next_match.start()):
                    match = next_match
                    end_pos = next_match.start()
                    found_non_abbrev = True
                    break
                search_start = next_match.end()
            if not found_non_abbrev:
                break

        sentence_end = match.start() + 1
        candidate = remaining[:sentence_end].strip()
        after = remaining[match.end() :]

        if len(candidate) < MIN_SEGMENT_LENGTH and not force_flush:
            if sentences:
                pass
            else:
                has_longer = False
                scan = after
                while True:
                    next_m = _SENTENCE_END.search(scan)
                    if next_m is None:
                        break
                    if _is_abbreviation(scan, next_m.start()):
                        scan = scan[next_m.end() :]
                        continue
                    next_candidate = scan[: next_m.start() + 1].strip()
                    if len(next_candidate) >= MIN_SEGMENT_LENGTH:
                        has_longer = True
                        break
                    scan = scan[next_m.end() :]
                if not has_longer:
                    break

        for segment in _split_long_segment(candidate):
            sentences.append(segment)
        remaining = after

    if force_flush and remaining.strip():
        for segment in _split_long_segment(remaining.strip()):
            sentences.append(segment)
        remaining = ""

    return sentences, remaining
