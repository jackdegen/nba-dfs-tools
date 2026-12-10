"""Name keys that match the same player across DraftKings, box scores and odds feeds."""

import re
import unicodedata
from difflib import SequenceMatcher, get_close_matches

NAME_ALIASES: dict[str, str] = {"gg jackson": "gregory jackson", "herb jones": "herbert jones", "alex sarr": "alexandre sarr", "egor diomin": "egor demin", "egor dmin": "egor demin", "elijah harkless": "ej harkless"}


CYRILLIC = str.maketrans({"ё": "e", "Ё": "E", "е": "e", "а": "a", "о": "o", "і": "i"})


def normalize_name(name: str) -> str:
    """Lower-case ASCII key for matching names across sources.

    Accents, punctuation and generational suffixes are dropped; known nicknames map to
    one spelling through :data:`NAME_ALIASES`.

    Example:
        ``"Kristaps Porziņģis"`` -> ``"kristaps porzingis"``; ``"Jaime Jaquez Jr."`` ->
        ``"jaime jaquez"``; ``"Kel'el Ware"`` -> ``"kelel ware"``.
    """
    s = unicodedata.normalize("NFKD", str(name).translate(CYRILLIC)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s)
    key = " ".join(re.sub(r"[^a-z ]", "", s).split())
    return NAME_ALIASES.get(key, key)


def resolve_names(specs: list[str], names: list[str], flag: str) -> list[int]:
    """Positions in ``names`` of each requested player, matched by normalized key.

    An unknown name stops the run with the closest matches: a silently ignored
    override is worse than none.

    Raises:
        SystemExit: When a name is not found.
    """
    keys = {normalize_name(n): i for i, n in enumerate(names)}
    out: list[int] = []
    for spec in specs:
        key = normalize_name(spec.strip())
        if key not in keys:
            close = get_close_matches(spec.strip(), names, n=3)
            raise SystemExit(f"{flag}: {spec.strip()!r} is not on the slate" + (f" (closest: {', '.join(close)})" if close else ""))
        out.append(keys[key])
    return out


def similar(a: str, b: str, threshold: float = 0.85) -> bool:
    """Same person under two keys: one is a word-prefix of the other, or they are at least ``threshold`` alike.

    Example:
        ``"tristan da"`` / ``"tristan da silva"`` (a scraper cut the name at the
        particle) and ``"ron holland"`` / ``"ronald holland"`` both qualify.
    """
    if a == b:
        return True
    prefix = b.startswith(a + " ") or a.startswith(b + " ")
    return prefix or SequenceMatcher(None, a, b).ratio() >= threshold
