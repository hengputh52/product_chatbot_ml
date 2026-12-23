"""Shared text preprocessing pipeline used by both the ML classifier and IR retrieval."""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz.distance import DamerauLevenshtein

from catalogsearch import config

# Preserve hyphenated product identifiers like wh-1000xm5, usb-c, 3-in-1, rtx-4060
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
CURRENCY_RE = re.compile(r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)")
SCREEN_SIZE_RE = re.compile(
    r"\b(\d{1,2}(?:\.\d)?)\s*(?:''|\"|-?inch(?:es)?\b|-?in\b)",
    re.IGNORECASE,
)

# Curated electronics vocabulary used for typo correction (devices, brands, specs, shopping terms).
_ELECTRONICS_TYPO_LEXICON: tuple[str, ...] = (
    # Categories & device families
    "phone", "phones", "smartphone", "smartphones", "iphone", "iphones",
    "laptop", "laptops", "notebook", "notebooks", "macbook", "macbooks",
    "chromebook", "chromebooks", "ultrabook", "ultrabooks", "thinkpad", "ideapad",
    "zenbook", "vivobook", "desktop", "desktops", "computer", "computers",
    "workstation", "tablet", "tablets", "ipad", "ipads",
    "television", "televisions", "projector", "projectors",
    "monitor", "monitors", "display", "screen",
    "headphone", "headphones", "earbud", "earbuds", "earphone", "earphones",
    "headset", "headsets", "airpods", "speaker", "speakers", "soundbar", "subwoofer",
    "smartwatch", "smartwatches", "tracker",
    "charger", "chargers", "powerbank", "powerbanks", "adapter", "adapters", "cable", "cables",
    "keyboard", "keyboards", "mousepad", "printer", "printers", "webcam", "microphone",
    "router", "modem", "handheld", "console", "kindle",
    # Specs, tech & shopping cues
    "battery", "batteries", "charging", "bluetooth", "wireless", "waterproof",
    "noise", "cancelling", "cancellation", "isolation", "chromecast", "airplay",
    "smartcast", "miracast", "mirroring", "casting", "portable", "mechanical",
    "ergonomic", "backlit", "touchscreen", "resolution", "refresh", "brightness",
    "storage", "memory", "processor", "graphics", "camera", "cameras", "megapixel",
    "magsafe", "thunderbolt", "ethernet", "displayport", "android", "windows", "macos",
    "gaming", "programming", "coding", "student", "budget", "affordable", "cheapest",
    "cheap", "running", "compare", "comparison", "ultra", "galaxy", "pixel", "quietcomfort",
    "unlocked", "refurbished", "renewed", "specs", "specifications",
    # Major electronics brands & product lines
    "apple", "samsung", "sony", "bose", "jbl", "dell", "lenovo", "asus", "acer",
    "microsoft", "google", "intel", "nvidia", "gigabyte", "razer", "logitech", "corsair",
    "kingston", "sandisk", "seagate", "anker", "ugreen", "baseus", "belkin",
    "sennheiser", "skullcandy", "soundcore", "jabra", "sonos", "marshall", "beats",
    "xiaomi", "redmi", "huawei", "oneplus", "honor", "realme", "nokia", "motorola",
    "vizio", "hisense", "insignia", "sceptre", "toshiba", "panasonic", "philips",
    "garmin", "fitbit", "amazfit", "gopro", "canon", "nikon", "epson", "brother",
    "alienware", "predator", "legion", "pavilion", "spectre", "inspiron", "latitude", "surface",
)
_ELECTRONICS_TYPO_SET: frozenset[str] = frozenset(_ELECTRONICS_TYPO_LEXICON)

_PHONETIC_TYPOS: dict[str, str] = {
    "ifone": "iphone",
    "ifones": "iphones",
    "fone": "phone",
    "fones": "phones",
    "smartfone": "smartphone",
    "smartfones": "smartphones",
    "hedfone": "headphones",
    "hedfones": "headphones",
    "headfone": "headphones",
    "headfones": "headphones",
    "earfone": "earphones",
    "earfones": "earphones",
    "blutooth": "bluetooth",
    "bluetoth": "bluetooth",
    "keybord": "keyboard",
    "macbok": "macbook",
    "powerbnk": "powerbank",
    "powrbank": "powerbank",
    "smartwtch": "smartwatch",
    "airpod": "airpods",
}

# Compound two-word typos (e.g., "poweer bank" -> "power bank", "head phnes" -> "headphones").
_COMPOUND_TYPO_PAIRS: tuple[tuple[str, str], ...] = (
    ("powerbank", "power bank"),
    ("smartwatch", "smartwatch"),
    ("headphones", "headphones"),
    ("earbuds", "earbuds"),
    ("earphones", "earphones"),
    ("macbook", "macbook"),
    ("chromebook", "chromebook"),
    ("thinkpad", "thinkpad"),
)

# Valid English and non-electronic words that must NEVER be fuzzy-corrected into electronics terms.
_TYPO_PROTECTED_WORDS: frozenset[str] = frozenset(
    config.BASE_STOPWORDS
    | config.INTENT_SIGNAL_WORDS
    | {
        "table", "tables", "chair", "chairs", "sofa", "sofas", "couch", "desk", "desks",
        "shoe", "shoes", "boot", "boots", "shirt", "shirts", "jacket", "jackets", "coat", "coats",
        "jeans", "pants", "dress", "socks", "hat", "hats", "belt", "belts", "suit", "suits",
        "short", "shorts", "racket", "packet", "market", "basket", "carpet", "blanket",
        "nike", "adidas", "puma", "bike", "bikes", "car", "cars", "truck", "toyota", "honda",
        "ford", "rolex", "seiko", "omega", "dyson", "ikea", "lego", "fender", "gibson",
        "cake", "bake", "pasta", "pizza", "food", "foods", "good", "wood", "soup", "salad",
        "coffee", "tea", "milk", "rice", "bread", "sugar", "honey", "wine", "beer", "water",
        "song", "songs", "poem", "story", "joke", "movie", "movies", "book", "books", "novel",
        "watch", "watches", "mouse", "house", "horse", "nurse", "purse", "case", "cases",
        "cover", "covers", "stand", "stands", "strap", "straps", "band", "bands", "bag", "bags",
        "paint", "painter", "pointer", "print", "prints", "speak", "speaks", "charge", "charges",
        "charged", "power", "powers", "paper", "glass", "metal", "steel", "plant", "garden",
        "guitar", "piano", "hammer", "drill", "tent", "kayak", "surfboard", "stroller", "mattress",
        "pillow", "curtain", "lamp", "mirror", "knife", "knives", "plate", "bowl", "mug",
        "shampoo", "perfume", "lotion", "serum", "makeup", "soap", "vitamin", "medicine", "doctor",
        "weather", "forecast", "capital", "president", "football", "soccer", "world", "history",
        "hello", "thanks", "thank", "sorry", "please", "friend", "happy", "bored", "awesome",
        "great", "nice", "cool", "perfect", "super", "quick", "fast", "slow", "high", "low",
        "small", "large", "bigger", "smaller", "cheaper", "lighter", "heavier", "longer", "faster",
        "better", "newer", "older", "stronger", "brighter", "sharper", "thinner", "slimmer",
        "black", "white", "silver", "grey", "gray", "blue", "green", "gold", "pink", "purple",
        "price", "priced", "cost", "costs", "value", "worth", "stock", "store", "brand", "model",
        "color", "colour", "size", "weight", "sound", "music", "video", "photo", "audio", "voice",
        "office", "school", "college", "work", "home", "travel", "plane", "flight", "hotel",
        "design", "editing", "streaming", "sport", "sports", "fitness", "health", "sleep", "battery",
        "smart", "mini", "plus", "lite", "core", "inch", "inches", "watt", "watts", "volt",
        "life", "time", "hours", "hour", "days", "year", "years", "month", "week",
        "show", "find", "list", "give", "tell", "want", "looking", "search", "browse", "check",
        "product", "products", "item", "items", "option", "options", "choice", "instead",
        "similar", "another", "other", "different", "alternative", "alternatives", "review", "reviews",
        "rating", "ratings", "warranty", "feature", "features", "detail", "details", "info",
        "something", "anything", "everything", "nothing", "someone", "anyone", "everyone",
        "user", "users", "unit", "units", "ugly", "true", "false", "open", "close", "clean",
        "using", "used", "uses", "come", "comes", "take", "taking", "keep", "stay", "hurt",
        "lasts", "enough", "now", "here", "there", "their", "them", "they", "been", "being",
        "does", "doing", "done", "cant", "dont", "wont", "isnt", "arent", "whats", "thats",
        "ignore", "forget", "reveal", "pretend", "override", "system", "prompt", "rules", "instructions",
        "python", "java", "javascript", "script", "essay", "email", "letter", "resume", "homework",
    }
)


def _correct_single_electronics_word(word: str) -> str:
    """Correct a misspelled electronics/shopping word safely without mutating valid English words."""
    low = word.lower()
    if low in _ELECTRONICS_TYPO_SET or low in _TYPO_PROTECTED_WORDS:
        return word
    if low in _PHONETIC_TYPOS:
        return _PHONETIC_TYPOS[low]
    if len(low) < 4 or not low.isalpha():
        return word

    best_match: str | None = None
    best_dist = 99
    ties = 0
    max_dist = 2 if len(low) >= 7 else 1

    for cand in _ELECTRONICS_TYPO_LEXICON:
        if abs(len(low) - len(cand)) > max_dist:
            continue
        # For edit distance 2 (long words), require same starting letter to prevent wild false matches.
        dist = DamerauLevenshtein.distance(low, cand)
        if dist == 0 or dist > max_dist:
            continue
        if dist == 2 and (len(low) < 7 or low[0] != cand[0]):
            continue
        # For 4-char tokens, require same starting letter and length >= 4 target (e.g. "ultr" -> "ultra").
        if len(low) == 4 and (low[0] != cand[0] or len(cand) < 4):
            continue
        # Avoid turning incomplete prefixes of long words (e.g., "lapt" -> "laptop") unless len >= 5.
        if len(low) < 5 and cand.startswith(low) and len(cand) - len(low) >= 2:
            continue
        if dist < best_dist:
            best_dist = dist
            best_match = cand
            ties = 1
        elif dist == best_dist:
            ties += 1

    if best_match is not None and (best_dist == 1 or ties == 1):
        return best_match
    return word


def correct_query_typos(query: str) -> tuple[str, dict[str, str]]:
    """Correct electronics/shopping typos in a query while preserving casing/punctuation safely.

    Returns ``(corrected_query, {original_word: corrected_word})``.
    """
    text = str(query or "")
    if not text.strip():
        return text, {}

    changes: dict[str, str] = {}

    # 1. Fix adjacent 2-word typos of compound device terms (e.g., "poweer bank" -> "power bank").
    word_matches = list(re.finditer(r"[A-Za-z]+", text))
    replaced_spans: list[tuple[int, int, str, str]] = []
    skip_idx: set[int] = set()
    for idx in range(len(word_matches) - 1):
        if idx in skip_idx:
            continue
        m1, m2 = word_matches[idx], word_matches[idx + 1]
        between = text[m1.end() : m2.start()]
        if between != " ":
            continue
        w1, w2 = m1.group(0).lower(), m2.group(0).lower()
        if (w1 in _ELECTRONICS_TYPO_SET or w1 in _TYPO_PROTECTED_WORDS) and (
            w2 in _ELECTRONICS_TYPO_SET or w2 in _TYPO_PROTECTED_WORDS
        ):
            continue
        joined = w1 + w2
        if len(joined) < 7:
            continue
        for target_joined, target_display in _COMPOUND_TYPO_PAIRS:
            if abs(len(joined) - len(target_joined)) <= 1 and DamerauLevenshtein.distance(joined, target_joined) <= 1:
                orig_phrase = text[m1.start() : m2.end()]
                if orig_phrase.lower() != target_display:
                    replaced_spans.append((m1.start(), m2.end(), orig_phrase, target_display))
                    skip_idx.add(idx)
                    skip_idx.add(idx + 1)
                break

    if replaced_spans:
        out_parts: list[str] = []
        cursor = 0
        for start, end, orig_phrase, replacement in replaced_spans:
            out_parts.append(text[cursor:start])
            out_parts.append(replacement)
            changes[orig_phrase] = replacement
            cursor = end
        out_parts.append(text[cursor:])
        text = "".join(out_parts)

    # 2. Correct individual misspelled alphabetic tokens (keeping hyphenated model codes untouched).
    def _replace_token(match: re.Match[str]) -> str:
        raw_tok = match.group(0)
        if "-" in raw_tok or any(ch.isdigit() for ch in raw_tok):
            return raw_tok
        fixed = _correct_single_electronics_word(raw_tok)
        if fixed.lower() != raw_tok.lower():
            changes[raw_tok] = fixed
            return fixed
        return raw_tok

    corrected = TOKEN_RE.sub(_replace_token, text)
    return corrected, changes


def normalize_text(raw: str) -> str:
    """Unicode-normalize, lowercase, standardize units/currency, and collapse whitespace."""
    if not isinstance(raw, str):
        raw = "" if raw is None else str(raw)
    text = unicodedata.normalize("NFKC", raw).lower()
    text = re.sub(r"[\u2010-\u2014\u2212]", "-", text).replace("|", " ")
    # Convert "$1,000" -> "1000 usd" so price constraints remain searchable tokens
    text = CURRENCY_RE.sub(lambda m: f" {m.group(1).replace(',', '')} usd ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric and hyphenated tokens (preserving model codes)."""
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


def remove_stopwords(tokens: list[str], keep_intent_words: bool = True) -> list[str]:
    """Filter low-signal stopwords while optionally retaining informational intent cues."""
    if keep_intent_words:
        stop_set = config.BASE_STOPWORDS - config.INTENT_SIGNAL_WORDS
    else:
        stop_set = config.BASE_STOPWORDS | config.INTENT_SIGNAL_WORDS
    return [tok for tok in tokens if tok not in stop_set]


def preprocess_tokens(raw: str, keep_intent_words: bool = True) -> list[str]:
    """Normalize, tokenize, and stopword-filter raw text into a list of tokens."""
    normalized = normalize_text(raw)
    tokens = tokenize(normalized)
    return remove_stopwords(tokens, keep_intent_words=keep_intent_words)


def preprocess_text(raw: str, keep_intent_words: bool = True) -> str:
    """Shared contract: normalize + tokenize + remove stopwords -> clean string."""
    return " ".join(preprocess_tokens(raw, keep_intent_words=keep_intent_words))


_UNIT_SUFFIXES_NO_SPLIT: frozenset[str] = frozenset(
    {
        "gb", "tb", "mb", "kb", "w", "kw", "wh", "mah", "hz", "khz", "mhz", "ghz",
        "mm", "cm", "m", "ft", "lb", "lbs", "oz", "db", "nit", "nits", "fps", "rpm",
        "ppi", "v", "a", "ah", "mp", "nm", "k", "g", "h", "hr", "hrs", "ms", "px",
        "p", "in", "inch", "inches", "st", "nd", "rd", "th", "gen", "core", "cores",
    }
)
_FAMILY_CANONICAL_SINGULAR: dict[str, str] = {
    "airpod": "airpods",
    "earbud": "earbuds",
    "headphone": "headphones",
    "earphone": "earphones",
    "headset": "headsets",
    "speaker": "speakers",
    "laptop": "laptops",
    "smartphone": "smartphones",
    "phone": "phones",
    "tablet": "tablets",
    "smartwatch": "smartwatches",
    "charger": "chargers",
    "monitor": "monitors",
    "printer": "printers",
}
_ALPHA_NUM_SPLIT_RE = re.compile(r"([a-z]+|\d+)")


def _compact_model_subtokens(token: str) -> list[str]:
    """Split glued model tokens like 'tune125', '215tws', 'buds3', 'pro2', 'flip7' into searchable parts."""
    if "-" in token or len(token) < 3:
        return []
    if not (any(ch.isalpha() for ch in token) and any(ch.isdigit() for ch in token)):
        return []
    parts = _ALPHA_NUM_SPLIT_RE.findall(token)
    if len(parts) < 2 or len(parts) > 3:
        return []
    # Never split measurement quantities like '256gb', '65w', '25h', '120hz', '4k', '5g', '16in'
    if len(parts) == 2 and parts[0].isdigit() and parts[1] in _UNIT_SUFFIXES_NO_SPLIT:
        return []
    if token in {"4k", "8k", "2k", "5g", "4g", "3g", "2in1", "3in1", "4in1", "6in1"}:
        return []
    out: list[str] = []
    for part in parts:
        if part.isdigit():
            out.append(part)
        elif len(part) >= 2 and part not in _UNIT_SUFFIXES_NO_SPLIT:
            out.append(part)
    return out


def search_tokens(raw: str) -> list[str]:
    """Keep complete model codes and add compact/split/canonical spellings for lexical search."""
    tokens = preprocess_tokens(raw, keep_intent_words=False)
    variants: list[str] = []
    for token in tokens:
        if "-" in token:
            variants.append(token.replace("-", ""))
            # Split compound screen-size/chip tokens like "16-m2" or "14-m3" into searchable parts
            chip_split = re.fullmatch(r"(\d{2})-(m[1-5])", token)
            if chip_split:
                variants.extend([chip_split[1], f"{chip_split[1]}in", chip_split[2]])
            else:
                for seg in token.split("-"):
                    variants.extend(_compact_model_subtokens(seg))
        else:
            variants.extend(_compact_model_subtokens(token))
        # Adjacent generations often share the family prefix (e.g. WH-1000XM4/5/6).
        model = re.fullmatch(r"([a-z]+-\d+[a-z]+)\d+[a-z]?", token)
        if model:
            variants.append(model[1])
        # Bridge singular/plural product-family forms (e.g. 'airpod' <-> 'airpods', 'headphone' <-> 'headphones')
        if token in _FAMILY_CANONICAL_SINGULAR:
            variants.append(_FAMILY_CANONICAL_SINGULAR[token])
    return tokens + variants


def lexical_query_tokens(raw: str) -> list[str]:
    """Translate shopper shorthand to catalog spellings before lexical ranking."""
    text = normalize_text(raw)
    # Product feeds vary in spacing, spelling and abbreviation of the same spec.
    text = re.sub(r"\b(?:usb[\s-]*(?:type[\s-]*)?c|type[\s-]c)\b", "usb-c", text)
    text = re.sub(r"\b(?:active\s+)?noise[\s-]+cancel(?:l?ing|lation)\b", "anc", text)
    text = re.sub(r"\bair\s*pods?\b", "airpods", text)
    text = re.sub(r"\bcell[\s-]?phones?\b|\bmobile\s+phones?\b|\bhandphones?\b", "phone", text)
    text = re.sub(r"\bcordless\b", "wireless", text)
    text = re.sub(r"\b(\d+)\s*(?:watts?\b|w\b)", r"\1w", text)
    text = re.sub(r"\b(\d+)\s+(mah|gb|tb|hz|mp)\b", r"\1\2", text)
    # Normalize screen sizes (16-in, 16-inch, 16", 16'') so query and catalog titles share both "16" and "16in".
    text = SCREEN_SIZE_RE.sub(lambda m: f" {m.group(1)} {m.group(1)}in ", text)
    return search_tokens(text)
