"""Clean and normalize scraped product records for indexing and analytics."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

from catalogsearch import config
from catalogsearch.data_collection.load_products import load_raw_products
from catalogsearch.preprocessing.text_pipeline import search_tokens

PRICE_RE = re.compile(r"([\d,]+(?:\.\d+)?)")
KNOWN_BRANDS: tuple[str, ...] = (
    "Apple", "Samsung", "Sony", "Bose", "Anker", "Dell", "HP", "Lenovo",
    "ASUS", "Acer", "MSI", "LG", "Google", "Microsoft", "JBL", "Logitech",
    "Razer", "Xiaomi", "Huawei", "OnePlus", "Sennheiser", "Beats", "UGREEN",
    "Baseus", "Remax", "Belkin", "Canon", "Epson", "Brother", "Intel", "AMD",
    "NVIDIA", "Corsair", "Kingston", "SanDisk", "Western Digital", "Seagate",
    "Gigabyte", "TP-Link", "JVC", "Panasonic", "Philips", "Nikon",
    "Motorola", "Oppo", "Vivo", "Honor", "Toshiba", "Nokia", "TCL", "Realme",
)
BRAND_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (brand, re.compile(rf"\b{re.escape(brand)}\b", re.IGNORECASE))
    for brand in KNOWN_BRANDS
]


OUTLIER_TITLE = re.compile(
    r"\b(?:ev|electric vehicle)\s+(?:fast\s+)?charg(?:er|ing station)s?\b"
    r"|(?=.*\bcisco\b)(?=.*\bvpn\b)(?=.*\brouter\b)", re.I,
)
# Standalone accessories/peripherals/parts that should NEVER appear as primary devices
# (only matched on primary_title after stripping "with/bundle/plus/free/(...)" add-on clauses).
STANDALONE_CASE_FOR_RE = re.compile(
    r"\b(?:(?:travel|protective|hard\s+shell|crystal\s+shield|bumper|silicone|tpu|jelly|folio|carry|charging)\s+)?"
    r"(?:cases?|covers?|sleeves?|skins?|bags?|pouches?|screen\s+protectors?|lens\s+protectors?)\s+(?:for|compatible\s+with)\b"
    r"|\b(?:hard\s+shell\s+ultra\s+thin|crystal\s+shield\s+case|bumper\s+case\s+cover|cleaner\s+kits?|cleaning\s+kits?|"
    r"astra\s+bag|wireless\s+microphones?.*charging\s+case|lock\s+socket)\b",
    re.I,
)
STANDALONE_ACCESSORY_RE = re.compile(
    r"\b(?:"
    r"(?:dual\s+)?(?:monitor|laptop|tv|tablet|phone|desk|floor)\s+stands?|\bstandy\b|"
    r"(?:wall|monitor|tv)\s+mounts?|"
    r"replacement\s+ear\s*(?:gels?|tips?|pads?|cushions?)|"
    r"(?:apple\s+)?pencil|focus\s+pen|mi\s*pad\s*\d*[a-z]?-?pen|"
    r"(?:mechanical|gaming|wireless|wired|magic|english|backlit\s+silicon)\s+keyboards?|^keyboards?\b|"
    r"keyboards?\s+(?:for|mi\s*pad|ipad|gaming|english|logitech)|"
    r"(?:gaming|wireless|wired|optical)\s+mouse|^mouse\b|mouse\s*pad|game\s*pad|"
    r"gaming\s+controller|flight\s+throttle|led\s+strip|"
    r"(?:cooler|cooling)\s+(?:x\s+)?fans?|cooler\s+fan|"
    r"usb[\s-]?c?\s+hub|hub\s*docking\s+station|docking\s+station|"
    r"deskphone\s+adapter|earbuds\s+hook|beanie\s+(?:wireless\s+)?hat|"
    r"staple\s+finisher|paper\s+tray|tray\s+for\s+printer|wireless\s+lan\s+module|"
    r"(?:apple|samsung)\s+connector\b|"
    r"(?:usb|usb[\s-]?c|usbc|type[\s-]?c|lightning|lighning|hdmi|dvi|vga|3\.5mm)\s+to\s+.+\s+(?:connector|adaptor|adapter|cable)"
    r")\b",
    re.I,
)
WATCH_STRAP_ONLY_RE = re.compile(
    r"\b(?:apple\s+watch|watch\s+ultra\d*|original\s+watch\s+ultra|original\s+strap)\b.*\bstraps?\b"
    r"|\bstraps?\s+(?:for|apple\s+watch)\b",
    re.I,
)
PRIMARY_DEVICE_PROTECT_RE = re.compile(
    r"\b(?:laptops?|notebooks?|macbooks?|desktops?|all[\s-]?in[\s-]?ones?|aio|mini\s*pcs?|"
    r"monitors?|smartphones?|cell\s*phones?|iphones?|moto\s+g|tablets?|ipads?|smart\s*tv|qled|oled\s+tv|hdtv|"
    r"watch\s+ultimate|printers?|photocopy|earbuds?|airpods|galaxy\s+buds|headphones?|headsets?)\b",
    re.I,
)
LAPTOP_IN_PC_TITLE = re.compile(
    r"\b(?:"
    r"macbook|laptop|notebook|^nb\b|surface\s+laptop|"
    r"dell\s+(?:xps\s+\d{2}|inspiron|g15\b|alienware\s+1[456]\b|(?:pro\s+)?1[456]\b)|"
    r"acer\s+(?:swift|aspire\d*|nitro\s+v\d|predator\s+(?:helios|pt\d+)|sp\d{3})|"
    r"asus\s+(?:vivobook\d*|zenbook\d*|expertbook|tuf\s+gaming|rog\s+(?:strix|zephyrus))|"
    r"lenovo\s+(?:thinkpad|ideapad|yoga|gaming\s+(?:legion\d*|loq))|"
    r"msi\s+(?:modern|summit|venture|cyborg|crosshair|stealth|raider)|"
    r"hp\s+victus|thinkpad\s+[a-z]\d{2}"
    r")\b",
    re.I,
)
STANDALONE_PC_COMPONENT_RE = re.compile(
    r"^(?:(?:acer|asus|gigabyte|msi|kfa2|zotac|pny|evga|sapphire|powercolor|xfx)\b.*\b(?:geforce\s+rtx|radeon\s+rx)\b|"
    r"intel\s+core\s+(?:ultra\s+\d|i[3579])[\s-]+\d{3,5}k[a-z]*(?:\s+plus)?$|"
    r"amd\s+ryzen\s+[3579]\s+\d{4}x?3?d?$)",
    re.I,
)
DESKTOP_PC_PROTECT_RE = re.compile(
    r"\b(?:desktop|d/t|dt\b|tower|aio|all[\s-]?in[\s-]?one|imac|mac\s+mini|mac\s+studio|mac\s+pro|"
    r"mini\s*pc|nuc|thinkcentre|optiplex|prodesk|elitedesk|veriton|custom\s+pc|pc\s+build|"
    r"aurora\s+act|workstation|server)\b",
    re.I,
)
CHARGER_PRIMARY_TITLE = re.compile(
    r"\b(?:(?:apple\s+watch|smart\s*watch|galaxy\s+watch|watch)\s+chargers?|"
    r"wireless\s+charger(?:\s+for\s+apple\s+watch)?|magnetic\s+charger|"
    r"dynamic\s+power\s+adapt(?:er|or)|power\s+adapt(?:er|or)\s+\d+w)\b",
    re.I,
)
EARBUD_WITH_CASE_TITLE = re.compile(
    r"\b(?:true\s+wireless\s+earbuds?|wireless\s+earbuds?|galaxy\s+buds\s*\d*|airpods)\b",
    re.I,
)
SPEAKER_PRIMARY_TITLE = re.compile(
    r"\b(?:bluetooth\s+speakers?|portable\s+(?:waterproof\s+|wireless\s+|bar\s+)?(?:mini\s+)?speakers?|"
    r"mini\s+speakers?|bar\s+speakers?|gaming\s+speakers?|soundbar|"
    r"multi[\s-]?media\s+speakers?|computer\s+speakers?|thunder\s+speaker|pillow\s+sleep\s+aid\s+speaker)\b",
    re.I,
)
HEADPHONE_PRIMARY_TITLE = re.compile(
    r"\b(?:headphones?|earbuds?|earphones?|headsets?|in[\s-]?ear|over[\s-]?ear|on[\s-]?ear)\b",
    re.I,
)
TV_ACCESSORY_TITLE = re.compile(
    r"\b(?:tv\s+stands?|tv\s+mounts?|wall\s+mounts?|tv\s+frames?|tv\s+legs?|replacement\s+leg|remote\s+controls?|antennas?)\b",
    re.I,
)
NON_TV_TITLE = re.compile(
    r"\b(?:socks|batman|joker|tv\s+series|television\s+series|microwave\s+oven)\b",
    re.I,
)

# Non-technical store/review spec keys excluded from lexical search text so negative reviews
# or payment boilerplate cannot hijack product relevance.
NON_TECHNICAL_SPEC_KEY_RE = re.compile(
    r"^(?:review\s+titles?|review\s+excerpts?|rating\s+count|discount(?:\s*\(%\))?|"
    r"price(?:\s*\([^)]+\))?|list\s+price.*|old\s+price|cash\s+back.*|stock|sku|"
    r"date\s+first\s+available|is\s+discontinued.*|best\s+sellers?\s+rank|customer\s+reviews?|"
    r"asin|department|call\s+us|min\.?\s*order|supplier|if\s+falcon|global|country\s+of\s+origin|"
    r"warranty|available\s+color|manufacturer)$",
    re.I,
)

# Store/promo/review keys stripped from displayed Technical Specifications
DISPLAY_SKIP_SPEC_KEY_RE = re.compile(
    r"^(?:review\s+titles?|review\s+excerpts?|rating\s+count|discount(?:\s*\(%\))?|"
    r"price(?:\s*\([^)]+\))?|list\s+price.*|old\s+price|cash\s+back.*|stock|"
    r"best\s+sellers?\s+rank|customer\s+reviews?|asin|department|call\s+(?:us|or\s+tele\s+us)|"
    r"min\.?\s*order|supplier|if\s+falcon|global|promotion\s+offer.*|available\s+color)$",
    re.I,
)

_STORE_BOILERPLATE_SEGMENTS_RE = re.compile(
    r"(?:"
    r"(?:can\s+)?pay\s+(?:by\s+)?aba[^|.\n]*|"
    r"binance\s+at\s+rate[^|.\n]*|"
    r"call\s+us\s*:?[^|.\n]*|"
    r"(?:if\s+)?falcon[^|.\n]*|"
    r"cash\s+back\s+off[^|.\n]*|"
    r"discount\s+from\s+off?i?cial\s+price[^|.\n]*|"
    r"promotion\s+offer\s*\([^)]*\)[^|.\n]*|"
    r"add\s+\$?\d+\s*\$?\s*(?:we?a?rr?anty|for)?[^|.\n]*|"
    r"\$?\s*\d+\s*\$?\s*offer\s*\$?\s*\d+\s*\$?[^|.\n]*|"
    r"in\s+stock\s*:?|"
    r"apple\s+store\s+warranty\s+\d+\s+year[^|.\n]*|"
    r"free\s+(?:case|screen|adaptor|adapter|helpmate)\s*(?:\(in\s+box\))?[^|.\n]*|"
    r"ធានា[១២12]ឆ្នាំ|"
    r"ទិញឥឡូវមានប្រមូសិនពិសេស|"
    r"khr\s+[\d,]+(?:\.\d+)?(?:\s*-\s*[\d,]+(?:\.\d+)?)?[^|.\n]*|"
    r"min\.?\s*order\s*:?\s*\d+[^|.\n]*|"
    r"\b\d+\s+sold\b[^|.\n]*|"
    r"\b(?:shenzhen|guangzhou|dongguan|ningbo|hangzhou|shanghai|beijing)\b[^.\n]*?(?:co\.?,?\s*ltd\.?|technology|electronics)[^|.\n]*|"
    r"\b\d+\s+yrs?\s+cn\b[^|.\n]*|"
    r"\b\d+\.\d+\s*/\s*5\.0\s*\(\d+\)[^|.\n]*|"
    r"\b\d+\+?\s+store\s+reviews?\b[^|.\n]*|"
    r"\b\d+%\s+reorder\s+rate\b[^|.\n]*|"
    r"[≤<=]\s*\d+h\s+response\s+time[^|.\n]*|"
    r"\b\d+\+?\s+views?\s+from\s+[a-z\s]+|"
    r"free\s+shipping\s+\d+-day\s+lowest[^|.\n]*|"
    r"(?:promotional\s+gift|factory\s+price|cross-border\s+sale|wholesale\s+price|hot\s+selling|select\s+certified|new\s+trending)\b[^|.\n]*|"
    r"this\s+pre-owned\s+or\s+refurbished\s+product\s+has\s+been\s+professionally\s+inspected.*|"
    r"how\s+a\s+product\s+becomes\s+part\s+of\s+amazon\s+renewed.*|"
    r"for\s+any\s+product\s+related\s+queries\s+contact\s+us\s+at\s*:?\s*\d+[^.]*\.?"
    r")",
    re.I,
)


def strip_store_boilerplate(text: str) -> str:
    """Remove store payment, wholesale, warranty-promo, and Amazon Renewed boilerplate while keeping real specs."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    cleaned = _STORE_BOILERPLATE_SEGMENTS_RE.sub(" ", raw)
    # Remove isolated wholesale/ad fragments leftover after Alibaba trimming
    cleaned = re.sub(r"\bAd\b(?=\s|$)", " ", cleaned)
    # Collapse leftover pipe separators and whitespace
    cleaned = re.sub(r"(?:\s*\|\s*){2,}", " | ", cleaned)
    cleaned = re.sub(r"^\s*[|•●:-]+\s*|\s*[|•●:-]+\s*$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


_ENRICHMENT_CACHE: dict[str, dict[str, Any]] | None = None


def load_catalog_enrichment(
    path: Path | None = None,
    *,
    force_reload: bool = False,
) -> dict[str, dict[str, Any]]:
    """Load optional curated spec/overview enrichment overrides from data/processed/catalog_enrichment.json."""
    global _ENRICHMENT_CACHE
    target = path or (config.PROCESSED_DATA_DIR / "catalog_enrichment.json")
    if path is None and _ENRICHMENT_CACHE is not None and not force_reload:
        return _ENRICHMENT_CACHE
    if not target.exists():
        data: dict[str, dict[str, Any]] = {}
    else:
        try:
            parsed = json.loads(target.read_text(encoding="utf-8"))
            data = parsed if isinstance(parsed, dict) else {}
        except Exception:
            data = {}
    if path is None:
        _ENRICHMENT_CACHE = data
    return data


def clean_display_specs(specs: dict[str, str]) -> dict[str, str]:
    """Drop store-promo, wholesale, and review-excerpt noise keys while keeping real technical specs."""
    cleaned: dict[str, str] = {}
    for k, v in (specs or {}).items():
        key = str(k).strip()
        val = str(v).strip()
        if not key or not val:
            continue
        if DISPLAY_SKIP_SPEC_KEY_RE.match(key):
            continue
        if val.lower() in {"language _ tag", "none", "n/a", "null", "nan"}:
            continue
        cleaned[key] = val
    return cleaned


def _extract_audio_battery_summary(corpus: str) -> str | None:
    """Capture both single-charge (with/without ANC) and total-with-case battery life accurately."""
    parts: list[str] = []
    # 1. Total with charging case (e.g. "Up to 30 hours of listening time with the case", "20 hours with charging case")
    case_m = re.search(
        r"(?:with\s+(?:the\s+)?(?:magsafe\s+)?charging\s+case[^|.;]{0,35}?(?:up\s+to\s+)?(\d{1,3})\s*(?:h(?:rs?|ours?)\b)|"
        r"(?:up\s+to\s+)?(\d{1,3})\s*(?:h(?:rs?|ours?)\b)[^|.;]{0,45}?(?:with\s+(?:the\s+)?(?:charging\s+)?case|total\s+(?:playtime|battery|listening)))",
        corpus,
        re.I,
    )
    case_hrs = int(case_m.group(1) or case_m.group(2)) if case_m else None

    # 2. Single-charge with ANC enabled
    anc_m = re.search(
        r"(?:up\s+to\s+)?(\d{1,2}(?:\.\d)?)\s*(?:h(?:rs?|ours?)\b|\bof\s+listening\s+time)\s*(?:of\s+)?(?:battery(?:\s+life)?|listening\s+time|playtime|playback)?[^|.;]{0,45}?(?:with\s+(?:either\s+)?active\s+noise\s+cancel(?:l?ing|lation)|\banc\b)",
        corpus,
        re.I,
    )
    anc_hrs = anc_m.group(1) if anc_m else None

    # 3. Single-charge general / noise control off
    single_m = re.search(
        r"(?:up\s+to\s+)?(\d{1,2}(?:\.\d)?)\s*(?:h(?:rs?|ours?)\b)\s*(?:of\s+)?(?:battery(?:\s+life)?|listening\s+time|playtime|playback)\s+on\s+a\s+single\s+charge(?![^|.;]{0,30}active\s+noise)",
        corpus,
        re.I,
    )
    single_hrs = single_m.group(1) if single_m else None

    # 4. Transparency mode (e.g. AirPods Pro 3: "Up to 10 hrs of battery life in Transparency")
    trans_m = re.search(
        r"(?:up\s+to\s+)?(\d{1,2})\s*(?:h(?:rs?|ours?)\b)[^|.;]{0,35}?transparency",
        corpus,
        re.I,
    )
    trans_hrs = trans_m.group(1) if trans_m else None

    if single_hrs and anc_hrs and single_hrs != anc_hrs:
        parts.append(f"Up to {single_hrs}h single charge ({anc_hrs}h with ANC)")
    elif anc_hrs:
        parts.append(f"Up to {anc_hrs}h with ANC")
    elif single_hrs:
        parts.append(f"Up to {single_hrs}h single charge")

    if trans_hrs and trans_hrs != anc_hrs and trans_hrs != single_hrs:
        parts.append(f"up to {trans_hrs}h Transparency")
    if case_hrs and 4 <= case_hrs <= 200:
        parts.append(f"up to {case_hrs}h with charging case")

    if parts:
        summary = ", ".join(parts)
        return summary[0].upper() + summary[1:]

    # Fallback: general hours battery/playtime mention (e.g. "40H Battery Life", "Up to 21 Hours Playtime")
    gen_m = re.search(
        r"\b(?:up\s+to\s+)?(\d{1,3})\s*(?:-\s*)?(?:h(?:rs?|ours?)\b|h\s+(?:battery|playtime))\s*(?:of\s+)?(?:battery(?:\s+life)?|playtime|playback|listening\s+time|total)?",
        corpus,
        re.I,
    )
    if gen_m:
        hrs = int(gen_m.group(1))
        if 2 <= hrs <= 200:
            return f"Up to {hrs} hours"
    return None


def _extract_ptc_bullet_specs(desc: str) -> dict[str, str]:
    """Parse structured '● Key Value' hardware specs common in ptc_computer listings."""
    if "●" not in desc and "•" not in desc:
        return {}
    out: dict[str, str] = {}
    segments = re.split(r"[●•|]+", desc)
    key_map: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"^(?:cpu|processor)\b[:\s-]*(.+)$", re.I), "Processor"),
        (re.compile(r"^(?:ram|memory)\b[:\s-]*(.+)$", re.I), "RAM"),
        (re.compile(r"^(?:ssd(?:\s+internal)?|hdd|storage)\b[:\s-]*(.+)$", re.I), "Storage"),
        (re.compile(r"^(?:vga(?:\s+card)?|gpu|graphics(?:\s+card)?)\b[:\s-]*(.+)$", re.I), "Graphics"),
        (re.compile(r"^(?:mainboard|motherboard)\b[:\s-]*(.+)$", re.I), "Motherboard"),
        (re.compile(r"^(?:operating\s+system|os)\b[:\s-]*(.+)$", re.I), "Operating System"),
        (re.compile(r"^(?:display|screen)\b[:\s-]*(.+)$", re.I), "Display"),
        (re.compile(r"^(?:battery)\b[:\s-]*(.+)$", re.I), "Battery"),
        (re.compile(r"^(?:casing|case|chassis|power\s+supply|psu)\b[:\s-]*(.+)$", re.I), "Chassis / PSU"),
        (re.compile(r"^(?:connectivity|wireless|network|ports?)\b[:\s-]*(.+)$", re.I), "Connectivity"),
        (re.compile(r"^(?:weight)\b[:\s-]*(.+)$", re.I), "Weight"),
    )
    for seg in segments:
        seg_clean = re.sub(r"\s+", " ", seg).strip(" ,;:-")
        if len(seg_clean) < 4:
            continue
        for pat, canon_key in key_map:
            m = pat.match(seg_clean)
            if m and canon_key not in out:
                val = m.group(1).strip(" ,;:-")
                if canon_key == "Operating System":
                    val = re.sub(r"^free\s+install\s+", "", val, flags=re.I)
                    val = re.sub(r"\bwin\s*11\b", "Windows 11", val, flags=re.I)
                    val = re.sub(r"\bwin\s*10\b", "Windows 10", val, flags=re.I)
                if 2 <= len(val) <= 90:
                    out[canon_key] = val
                break
    return out


def _trim_at_sentence_boundary(text: str, max_chars: int = 620) -> str:
    """Trim clean text to <= max_chars without ever chopping mid-word or mid-sentence awkwardly."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= max_chars:
        return clean
    window = clean[:max_chars]
    # Prefer a complete sentence boundary in the back half of the window
    best_end = -1
    for m in re.finditer(r"[.!?](?=\s|$)", window):
        if m.end() >= int(max_chars * 0.45):
            best_end = m.end()
    if best_end > 0:
        return window[:best_end].strip()
    # Next prefer a clean pipe or semicolon clause break
    for sep in (" | ", "; "):
        idx = window.rfind(sep)
        if idx >= int(max_chars * 0.45):
            return window[:idx].rstrip(" ,;:-|") + "."
    # Fallback: word boundary + ellipsis
    cut = window.rsplit(" ", 1)[0].rstrip(" ,;:-|")
    return f"{cut}..."


def synthesize_overview(
    record: dict[str, Any],
    specs: dict[str, str],
    features: list[str],
    *,
    max_chars: int = 620,
) -> str:
    """Return a clean, boilerplate-free, sentence-complete Overview for UI and RAG."""
    title = re.sub(r"\s+", " ", str(record.get("title") or "")).strip()
    brand = str(record.get("brand") or "").strip()
    category = str(record.get("category") or "other").strip().lower()
    raw_desc = str(record.get("description") or "")
    cleaned_desc = strip_store_boilerplate(raw_desc)

    # Check if cleaned_desc is informative beyond merely repeating the product title
    norm_title = re.sub(r"[^a-z0-9]+", "", title.lower())
    norm_desc = re.sub(r"[^a-z0-9]+", "", cleaned_desc.lower())
    is_just_title = bool(norm_desc and norm_title and (norm_desc == norm_title or (len(norm_desc) <= len(norm_title) + 20 and norm_title in norm_desc)))

    if len(cleaned_desc) >= 65 and not is_just_title:
        return _trim_at_sentence_boundary(cleaned_desc, max_chars=max_chars)

    # Synthesize a factual 2-sentence overview strictly from verified title, category, and specs
    clean_title = re.sub(r"\s*\((?:OFF|In[- ]?Stock|Global|Free\s+Cases?|Original)[^)]*\)", "", title, flags=re.I)
    clean_title = re.sub(r"ធានា[១២12]ឆ្នាំ", "", clean_title).strip(" |:-")
    cat_labels = {
        "phone": "mobile phone",
        "laptop": "laptop",
        "pc": "desktop computer",
        "tablet": "tablet",
        "tv": "television",
        "monitor": "monitor",
        "headphones": "audio device",
        "speaker": "speaker",
        "smartwatch": "smartwatch",
        "charger": "charging adapter",
        "power_bank": "power bank",
        "printer": "printer",
        "accessories": "electronics accessory",
        "other": "electronics device",
    }
    cat_noun = cat_labels.get(category, "electronics device")
    brand_prefix = f"{brand} " if brand and brand.lower() not in {"unknown", "other"} and brand.lower() not in clean_title.lower() else ""
    lead = f"The {brand_prefix}{clean_title} is a {cat_noun}"
    if brand and brand.lower() not in {"unknown", "other"} and not brand_prefix:
        lead = f"The {clean_title} is a {brand} {cat_noun}"

    skip_ov_keys = {
        "date first available", "item model number", "model name", "units",
        "number of items", "brand", "brand name", "sku", "country of origin",
        "product dimensions", "package dimensions", "item dimensions lxwxh", "item weight",
    }
    spec_snippets: list[str] = []
    for k, v in (specs or {}).items():
        kl = k.lower().strip()
        if kl in skip_ov_keys or DISPLAY_SKIP_SPEC_KEY_RE.match(k):
            continue
        val = str(v).strip()
        if not val or len(val) > 70:
            continue
        if kl in {"processor", "ram", "storage", "graphics", "screen size", "display tech", "display", "battery life", "battery", "capacity", "output power", "noise cancellation", "audio chip", "water resistance", "camera", "network", "connectivity", "ports", "interface", "accessory type", "compatibility", "material", "cable length", "bluetooth", "audio tech", "smart platform", "refresh rate", "resolution", "printer type", "case size", "gps"}:
            spec_snippets.append(f"{k}: {val}")
        if len(spec_snippets) >= 6:
            break

    if spec_snippets:
        first = f"{lead} featuring {', '.join(spec_snippets[:3])}."
        if len(spec_snippets) > 3:
            second = f" Additional specifications include {', '.join(spec_snippets[3:6])}."
            return _trim_at_sentence_boundary(first + second, max_chars=max_chars)
        return _trim_at_sentence_boundary(first, max_chars=max_chars)

    if cleaned_desc and not is_just_title:
        return _trim_at_sentence_boundary(f"{lead}. {cleaned_desc}", max_chars=max_chars)
    return _trim_at_sentence_boundary(
        f"{lead} listed in the CatalogSearch {category.replace('_', ' ')} catalog.",
        max_chars=max_chars,
    )


def extract_structured_specs_and_features(
    record: dict[str, Any],
    *,
    apply_enrichment: bool = True,
    clean_keys: bool = True,
) -> tuple[dict[str, str], list[str]]:
    """Derive clean technical specs & concise feature highlights from title + description + specs."""
    title = str(record.get("title") or "")
    raw_desc = str(record.get("description") or "")
    desc = strip_store_boilerplate(raw_desc)
    existing_specs = _clean_specs(record.get("specs"))
    existing_features = _clean_features(record.get("features"))
    category = str(record.get("category") or "other").lower()
    product_id = str(record.get("product_id") or "")

    specs_blob = " ".join(
        f"{k} {v}" for k, v in existing_specs.items() if not NON_TECHNICAL_SPEC_KEY_RE.match(k)
    )
    corpus = f"{title} | {specs_blob} | {desc}"

    derived_specs = clean_display_specs(existing_specs) if clean_keys else dict(existing_specs)
    existing_keys_low = {k.lower() for k in derived_specs}
    extracted_highlights: list[str] = []

    def _add_spec(key: str, value: str, *, highlight: str | None = None, overwrite: bool = False) -> None:
        val = re.sub(r"\s+", " ", value).strip(" ,;:-|")
        if not val:
            return
        if overwrite or key.lower() not in existing_keys_low:
            derived_specs[key] = val
            existing_keys_low.add(key.lower())
        if highlight:
            extracted_highlights.append(highlight)

    # Apply curated enrichment overrides first (for known sparse branded items)
    if apply_enrichment and product_id:
        override = load_catalog_enrichment().get(product_id)
        if isinstance(override, dict):
            ov_specs = override.get("specs")
            if isinstance(ov_specs, dict):
                for ok, ov in ov_specs.items():
                    _add_spec(str(ok), str(ov), highlight=f"{ok}: {ov}" if len(str(ov)) <= 36 else None)

    # Pre-pass: structured bulleted specs (ptc_computer '● CPU ... | ● RAM ...')
    for bk, bv in _extract_ptc_bullet_specs(raw_desc).items():
        _add_spec(bk, bv, highlight=f"{bk}: {bv}" if len(bv) <= 38 else None)

    # Audio-specific specs (headphones & speakers)
    if category in {"headphones", "speaker"}:
        if m := re.search(r"\b(\d+(?:\.\d+)?\s*mm)\s+(?:dynamic\s+|bass\s+|neodymium\s+|titanium\s+|premium\s+)?(?:driver|earbud|speaker)", corpus, re.I):
            _add_spec("Driver Size", m.group(1), highlight=f"{m.group(1)} driver")
        if m := re.search(r"\b(apple\s+h[12]\s+(?:headphone\s+)?chip|h[12]\s+headphone\s+chip|apple-designed\s+h[12]\s+chip|\bh[12]\s+chip\b|integrated\s+processor\s+v[12]|qcc\d{4})\b", corpus, re.I):
            chip_val = re.sub(r"\s+", " ", m.group(1)).strip()
            if chip_val.lower() in {"h2 chip", "h2 headphone chip"}:
                chip_val = "Apple H2 chip"
            elif chip_val.lower() in {"h1 chip", "h1 headphone chip"}:
                chip_val = "Apple H1 chip"
            _add_spec("Audio Chip", chip_val, highlight=chip_val)
        if m := re.search(r"\b(adaptive\s+(?:anc|noise\s+cancel(?:l?ing|lation))|true\s+adaptive\s+noise\s+cancel(?:l?ing|lation)|active\s+noise\s+cancel(?:l?ing|lation)|signature\s+1000x\s+noise\s+cancel(?:l?ing|lation)|acoustic\s+noise\s+cancel(?:l?ing|lation)|\banc\b)", corpus, re.I):
            anc_val = "Active Noise Cancelling (ANC)" if m.group(1).lower() == "anc" else m.group(1).strip()
            _add_spec("Noise Cancellation", anc_val, highlight=anc_val)
        if m := re.search(r"\b(ip[x0-9][0-9k]?)\b", corpus, re.I):
            ip_val = m.group(1).upper()
            _add_spec("Water Resistance", f"{ip_val} dust/water resistant" if not ip_val.startswith("IPX") else f"{ip_val} water resistant", highlight=f"{ip_val} rated")
        elif re.search(r"\bwaterproof\b", corpus, re.I):
            _add_spec("Water Resistance", "Waterproof", highlight="Waterproof")
        elif re.search(r"\b(?:water[\s-]?resistant|sweat[\s-]?resistant|splash[\s-]?proof|sweat-\s*and\s*weather-resistant)\b", corpus, re.I):
            _add_spec("Water Resistance", "Water/sweat resistant", highlight="Water/sweat resistant")
        bat_summary = _extract_audio_battery_summary(corpus)
        if bat_summary:
            _add_spec("Battery Life", bat_summary, highlight=bat_summary if len(bat_summary) <= 42 else bat_summary.split(",")[0])
        if m := re.search(r"\b(?:bluetooth|bt)\s*v?(\d(?:\.\d)?)\b", corpus, re.I):
            if not any("bluetooth" in str(v).lower() for v in derived_specs.values()):
                _add_spec("Bluetooth", f"Bluetooth {m.group(1)}", highlight=f"Bluetooth {m.group(1)}")
            else:
                extracted_highlights.append(f"Bluetooth {m.group(1)}")
        elif re.search(r"\bbluetooth\b", corpus, re.I):
            _add_spec("Connectivity", "Bluetooth", highlight="Bluetooth")
        if m := re.search(r"\b(\d{2}\s*hz?\s*[-–]\s*\d{2,5}\s*k?hz)\b", corpus, re.I):
            _add_spec("Frequency Response", m.group(1), highlight=f"Freq {m.group(1)}")
        codecs = sorted({c.upper() if len(c) <= 4 else c.title() for c in re.findall(r"\b(?:ldac|aptx(?:\s+hd|\s+adaptive)?|aac|hi-res\s+audio|spatial\s+audio|lossless\s+audio|dolby\s+atmos)\b", corpus, re.I)})
        if codecs:
            codec_str = ", ".join(codecs[:4])
            _add_spec("Audio Tech", codec_str, highlight=codec_str)
        if m := re.search(r"\b(jbl\s+(?:pure\s+bass|pro\s+sound|signature\s+sound)|tuned\s+by\s+akg|extra\s+bass|deep\s+bass|adaptive\s+eq|multipoint\s+connection|dual\s+connect|ambient\s+aware|smart\s+ambient)\b", corpus, re.I):
            _add_spec("Sound Profile", m.group(1), highlight=m.group(1))
        if category == "speaker" and (m := re.search(r"\b(\d{1,4})\s*(?:watts?|w)\b", corpus, re.I)):
            _add_spec("Output Power", f"{m.group(1)}W", highlight=f"{m.group(1)}W")
        if re.search(r"\b(?:usb[\s-]?c|usbc|type[\s-]?c)\b", corpus, re.I):
            if re.search(r"\bear\s*phone", title, re.I):
                _add_spec("Connectivity", "Wired (USB-C)", highlight="USB-C Wired")
            elif re.search(r"\bno\s+wireless\s+charging\b", corpus, re.I):
                _add_spec("Charging", "USB-C Charging Case (wired)")
            elif re.search(r"\bwireless\s+charging(?:\s+case)?\b|\bmagsafe\b", corpus, re.I):
                _add_spec("Charging", "USB-C / Wireless Charging Case")
            else:
                _add_spec("Charging", "USB-C")
        elif re.search(r"\bno\s+wireless\s+charging\b", corpus, re.I):
            _add_spec("Charging", "Wired Charging Case (no wireless charging)")
        elif re.search(r"\bwireless\s+charging(?:\s+case)?\b", corpus, re.I):
            _add_spec("Charging", "Wireless Charging Case")
        if re.search(r"\b(?:3\.5\s*mm|jack\s*3\.5|ear\s*phone\s+3\.5)\b", corpus, re.I):
            _add_spec("Connectivity", "Wired (3.5mm Jack)", highlight="3.5mm Wired")
        elif re.search(r"\bear\s*phone.*(?:lightning|lighning)\b", corpus, re.I):
            _add_spec("Connectivity", "Wired (Lightning)", highlight="Lightning Wired")
        if re.search(r"\b(?:true\s+wireless|tws|airpods|galaxy\s+buds|freebuds|enco\s+buds|linkbuds)\b", corpus, re.I) and "max" not in title.lower():
            _add_spec("Form Factor", "True Wireless Earbuds")
        elif re.search(r"\bover[\s-]?ear\b|\bairpods\s+max\b|\bgaming\s+headset\b", corpus, re.I):
            _add_spec("Form Factor", "Over-Ear")
        elif re.search(r"\bon[\s-]?ear\b", corpus, re.I):
            _add_spec("Form Factor", "On-Ear")
        elif re.search(r"\bear\s*phone", title, re.I):
            _add_spec("Form Factor", "In-Ear Earphones")
        elif re.search(r"\bwired\b", title, re.I) and category == "headphones":
            _add_spec("Connectivity", "Wired")
        elif category == "speaker":
            if re.search(r"\bsoundbar\b", corpus, re.I):
                _add_spec("Form Factor", "Soundbar")
            elif re.search(r"\bportable|mini|boombox|partybox|go\s*\d\b", corpus, re.I):
                _add_spec("Form Factor", "Portable Wireless Speaker")
            else:
                _add_spec("Form Factor", "Speaker")

    # Compute / Mobile / Tablet specs (laptop, pc, phone, tablet)
    if category in {"laptop", "pc", "phone", "tablet"}:
        if m := re.search(
            r"\b(apple\s+m[1-5](?:\s+(?:pro|max|ultra))?|m[1-5](?:\s+(?:pro|max|ultra))?\s+chip|"
            r"intel\s+core\s+(?:ultra\s+\d|i[3579](?:-\d{4,5}[a-z0-9]*)?)|core\s+i[3579](?:-\d{4,5}[a-z0-9]*)?|"
            r"intel\s+(?:celeron|pentium|xeon|n\d{3,4}|dual[\s-]?core|quad[\s-]?core)(?:\s+[a-z0-9-]{2,10})?|"
            r"amd\s+ryzen\s+[3579](?:\s+\d{4}[a-z0-9]*)?|ryzen\s+[3579](?:\s+\d{4}[a-z0-9]*)?|"
            r"snapdragon\s+[a-z0-9\s+]{2,18}|mediatek\s+(?:dimensity|helio)\s+[a-z0-9\s+]{2,14}|"
            r"exynos\s+\d{3,4}|tensor\s+g\d|a1[2-9]\s*(?:bionic|pro)?)\b",
            corpus,
            re.I,
        ):
            _add_spec("Processor", m.group(1), highlight=m.group(1))
        if m := re.search(
            r"\b(nvidia\s+(?:geforce\s+)?(?:rtx|gtx|gt)\s*\d{3,4}(?:\s*(?:ti|super|max-q))?|"
            r"(?:rtx|gtx|gt)\s*\d{3,4}(?:\s*(?:ti|super))?|"
            r"amd\s+radeon\s+(?:rx\s*\d{3,4}[a-z]*|vega\s*\d+|graphics)|intel\s+(?:iris\s+(?:xe|plus)|arc|uhd)\s*graphics?)\b",
            corpus,
            re.I,
        ):
            _add_spec("Graphics", m.group(1), highlight=m.group(1))
        # Shorthand '1T+24G', '512G+12', '128G+12G', '256G|8G', '8+256GB'
        if m := re.search(r"\b(\d)\s*t(?:b)?\s*[+|/]\s*(\d{1,2})\s*g(?:b)?\b", corpus, re.I):
            _add_spec("Storage", f"{m.group(1)}TB", highlight=f"{m.group(1)}TB storage")
            _add_spec("RAM", f"{m.group(2)}GB", highlight=f"{m.group(2)}GB RAM")
        elif m := re.search(r"\b(\d{1,4})\s*g(?:b)?\s*[+|/]\s*(\d{1,4})\s*(?:g(?:b)?)?\b", corpus, re.I):
            a, b = int(m.group(1)), int(m.group(2))
            if a != b and min(a, b) <= 32 and max(a, b) >= 32:
                ram_v, sto_v = min(a, b), max(a, b)
                _add_spec("RAM", f"{ram_v}GB", highlight=f"{ram_v}GB RAM")
                _add_spec("Storage", f"{sto_v}GB", highlight=f"{sto_v}GB storage")
        if m := re.search(r"\b(\d{1,3}\s*gb)\s*(?:-?\s*ddr[345]|ram|lpddr[45]x?|unified\s+memory|memory)\b|\bram\s+(\d{1,3}\s*gb)\b", corpus, re.I):
            ram_val = (m.group(1) or m.group(2)).upper().replace(" ", "")
            _add_spec("RAM", ram_val, highlight=f"{ram_val} RAM")
        elif m := re.search(r"\b(\d{1,2})\s*gb?\s*[/+]\s*(\d{1,4}\s*(?:gb|tb))\b", corpus, re.I):
            _add_spec("RAM", f"{m.group(1)}GB", highlight=f"{m.group(1)}GB RAM")
            _add_spec("Storage", m.group(2).upper().replace(" ", ""), highlight=f"{m.group(2).upper()} storage")
        if m := re.search(r"\b(\d{2,4}\s*(?:gb|tb))\s*(?:nvme\s+|pcie\s+|emmc\s+)?(?:ssd|hdd|storage|rom|flash|emmc|internal)\b|\b(?:ssd|ss)(?:\s+internal)?\s*(\d{2,4}\s*(?:gb|tb))\b", corpus, re.I):
            sto_val = (m.group(1) or m.group(2)).upper().replace(" ", "")
            _add_spec("Storage", sto_val, highlight=f"{sto_val} storage")
        elif category in {"phone", "tablet"} and (m := re.search(r"\b(32|64|128|256|512|1024)\s*g(?:b)?\b|\b(1|2)\s*tb\b", title, re.I)):
            cap = f"{m.group(1)}GB" if m.group(1) else f"{m.group(2)}TB"
            _add_spec("Storage", cap, highlight=f"{cap} storage")
        if m := re.search(r"\b(windows\s+1[01](?:\s+(?:pro|home|s))?|win\s*1[01]|macos|chrome\s*os|ipados|android\s*\d{0,2}|ios\s*\d{0,2}|ubuntu|linux)\b", corpus, re.I):
            os_val = re.sub(r"\bwin\s*(1[01])\b", r"Windows \1", m.group(1).strip(), flags=re.I)
            _add_spec("Operating System", os_val, highlight=os_val)
        if re.search(r"\b(?:touch\s*screen|2[\s-]?in[\s-]?1|convertible)\b", corpus, re.I):
            _add_spec("Touchscreen", "Yes", highlight="Touchscreen")
        if category == "tablet" and re.search(r"\b(?:apple\s+pencil|s[\s-]?pen|stylus)\b", corpus, re.I):
            _add_spec("Stylus Support", "Supported", highlight="Stylus support")

    # Phone & Tablet camera, cellular, battery, IP rating
    if category in {"phone", "tablet"}:
        if m := re.search(r"\b(\d{2,3}\s*mp)\b", corpus, re.I):
            _add_spec("Camera", m.group(1).upper(), highlight=f"{m.group(1).upper()} camera")
        if m := re.search(r"\b(\d{4,5}\s*mah)\b", corpus, re.I):
            _add_spec("Battery", m.group(1), highlight=f"{m.group(1)} battery")
        if re.search(r"\b5g\b", corpus, re.I):
            _add_spec("Network", "5G", highlight="5G")
        elif re.search(r"\b(?:4g|lte)\b", corpus, re.I):
            _add_spec("Network", "4G LTE", highlight="4G LTE")
        if re.search(r"\bunlocked\b", corpus, re.I):
            _add_spec("Carrier Status", "Unlocked", highlight="Unlocked")
        if m := re.search(r"\b(ip6[578]|ip5[45])\b", corpus, re.I):
            _add_spec("Water Resistance", m.group(1).upper(), highlight=f"{m.group(1).upper()} water resistant")
        if m := re.search(r"\b(\d{2,3}\s*w)\s*(?:fast|super\s+fast|wired|wireless|turbo|hyper)?\s*charg", corpus, re.I):
            _add_spec("Fast Charging", m.group(1).upper(), highlight=f"{m.group(1).upper()} fast charge")

    # Display / TV / Monitor / Laptop / Phone / Tablet screen specs
    if category in {"tv", "monitor", "laptop", "phone", "tablet"}:
        if m := re.search(r"\b(\d{1,2}(?:\.\d)?)\s*(?:-?inch(?:es)?\b|-?in\b|''|\")", title, re.I):
            sz = float(m.group(1))
            if (category == "phone" and 4.0 <= sz <= 8.0) or (category == "tablet" and 6.0 <= sz <= 16.0) or (category == "laptop" and 10.0 <= sz <= 19.0) or (category == "monitor" and 13.0 <= sz <= 55.0) or (category == "tv" and 19.0 <= sz <= 100.0):
                _add_spec("Screen Size", f'{m.group(1)}"', highlight=f'{m.group(1)}" display')
        if m := re.search(r"\b(oled|qled|amoled|mini[\s-]?led|ips|va\s+panel|4k\s*uhd|4k|8k|2k|qhd|1440p|full\s*hd|fhd|1080p|720p|hd\s+ready|retina)\b", corpus, re.I):
            val = m.group(1).upper() if len(m.group(1)) <= 6 else m.group(1)
            _add_spec("Display Tech", val, highlight=val)
        if m := re.search(r"\b(\d{2,3}\s*hz)\b", corpus, re.I):
            _add_spec("Refresh Rate", m.group(1), highlight=m.group(1))
        if m := re.search(r"\b(hdr10\+?|dolby\s+vision|dolby\s+atmos|freesync|g-sync)\b", corpus, re.I):
            _add_spec("HDR / Sync", m.group(1), highlight=m.group(1))
        if category == "monitor" and (m := re.search(r"\b(\d(?:\.\d)?\s*ms)\b", corpus, re.I)):
            _add_spec("Response Time", m.group(1), highlight=f"{m.group(1)} response")
        if category == "tv":
            if m := re.search(r"\b(roku\s*tv|roku|google\s*tv|android\s*tv|fire\s*tv|webos|tizen|smartcast|chromecast|airplay)\b", corpus, re.I):
                _add_spec("Smart Platform", m.group(1), highlight=m.group(1))
            elif re.search(r"\bsmart\s+(?:led\s+|uhd\s+|4k\s+)?tv\b", corpus, re.I):
                _add_spec("Smart Platform", "Smart TV", highlight="Smart TV")

    # Smartwatch specs
    if category == "smartwatch":
        if m := re.search(r"\b(3[89]|4[0-9])\s*mm\b", corpus, re.I):
            _add_spec("Case Size", f"{m.group(1)}mm", highlight=f"{m.group(1)}mm case")
        if re.search(r"\bgps\b", corpus, re.I):
            _add_spec("GPS", "Built-in GPS", highlight="GPS")
        if m := re.search(r"\b(5\s*atm|10\s*atm|50m|100m|ip6[78]|wr50|swim[\s-]?proof|waterproof|water[\s-]?resistant)\b", corpus, re.I):
            _add_spec("Water Resistance", m.group(1), highlight=m.group(1))
        health = sorted({h.title() for h in re.findall(r"\b(?:heart\s+rate|spo2|blood\s+oxygen|ecg|sleep\s+tracking|fitness\s+tracker)\b", corpus, re.I)})
        if health:
            _add_spec("Health Sensors", ", ".join(health[:3]), highlight=", ".join(health[:2]))
        if m := re.search(r"\b(amoled|oled|retina|always[\s-]?on)\b", corpus, re.I):
            _add_spec("Display", m.group(1).upper() if len(m.group(1)) <= 6 else m.group(1), highlight=m.group(1))
        if m := re.search(r"\b(\d{1,2})\s*(?:days?|hours?|hrs?)\s*(?:battery|playtime|usage)?\b", corpus, re.I):
            _add_spec("Battery Life", m.group(0).strip(), highlight=f"{m.group(0).strip()} battery")
        if re.search(r"\b(?:lte|cellular|esim)\b", corpus, re.I):
            _add_spec("Connectivity", "Cellular / LTE", highlight="LTE")
        elif re.search(r"\bbluetooth\b", corpus, re.I):
            _add_spec("Connectivity", "Bluetooth", highlight="Bluetooth")

    # Printer specs
    if category == "printer":
        if m := re.search(r"\b(laser(?:jet)?|inkjet|ecotank|thermal|multifunction|all[\s-]?in[\s-]?one|scanner)\b", corpus, re.I):
            _add_spec("Printer Type", m.group(1).title(), highlight=m.group(1).title())
        if re.search(r"\bduplex\b|two[\s-]?sided", corpus, re.I):
            _add_spec("Duplex Printing", "Automatic 2-sided", highlight="Auto duplex")
        if m := re.search(r"\b(\d{1,3}\s*ppm)\b", corpus, re.I):
            _add_spec("Print Speed", m.group(1).upper(), highlight=m.group(1).upper())
        if m := re.search(r"\b(wi[\s-]?fi|wireless|ethernet|bluetooth|usb|airprint)\b", corpus, re.I):
            _add_spec("Connectivity", m.group(1), highlight=m.group(1))
        if m := re.search(r"\b(a3|a4|color|colour|monochrome|mono)\b", corpus, re.I):
            _add_spec("Format", m.group(1).upper() if len(m.group(1)) <= 2 else m.group(1).title(), highlight=m.group(1).upper() if len(m.group(1)) <= 2 else m.group(1).title())

    # Charger & Power Bank specs (supports 4-6 digit capacities like 10000mAh and compact PD20W/65W)
    if category in {"charger", "power_bank"}:
        if m := re.search(r"\b(\d{4,6}\s*mah|\d{1,3}(?:,\d{3})+\s*mah|\d+(?:\.\d+)?k\s*mah)\b", corpus, re.I):
            _add_spec("Capacity", m.group(1).replace(" ", ""), highlight=m.group(1).replace(" ", ""))
        if m := re.search(r"\b(?:pd\s*)?(\d{1,3}\s*w)\b", corpus, re.I):
            w_num = int(re.sub(r"\D+", "", m.group(1)))
            if 5 <= w_num <= 300:
                _add_spec("Output Power", f"{w_num}W", highlight=f"{w_num}W")
        if m := re.search(r"\b(\d+(?:\.\d+)?\s*v\s*/?\s*\d+(?:\.\d+)?\s*a|\d+(?:\.\d+)?\s*a)\b", corpus, re.I):
            _add_spec("Output Current", m.group(1).upper().replace(" ", ""), highlight=m.group(1).upper())
        if re.search(r"\bgan\b", corpus, re.I):
            _add_spec("Technology", "GaN Fast Charging", highlight="GaN")
        if m := re.search(r"\b((?:usb[\s-]?c|usbc|type[\s-]?c|usb[\s-]?a|usb|c|lightning|lighning)\s*(?:to|-to-|-)\s*(?:usb[\s-]?c|usbc|type[\s-]?c|usb[\s-]?a|c|lightning|lighning|micro[\s-]?usb))\b", corpus, re.I):
            iface = re.sub(r"\blighning\b", "Lightning", m.group(1).strip(), flags=re.I)
            iface = re.sub(r"\bc\s*(?:to|-to-|-)\s*c\b", "USB-C to USB-C", iface, flags=re.I)
            iface = re.sub(r"\bc\s*(?:to|-to-|-)\s*lightning\b", "USB-C to Lightning", iface, flags=re.I)
            iface = re.sub(r"\busb\s+to\s+c\b", "USB-A to USB-C", iface, flags=re.I)
            _add_spec("Interface", iface, highlight=iface)
        if re.search(r"\b(?:usb[\s-]?c|usbc|type[\s-]?c|c\s+to\s+c|c\s+to\s+lightning)\b", corpus, re.I):
            _add_spec("Ports", "USB-C", highlight="USB-C")
        elif re.search(r"\bdual\s+usb\b|\b\d+\s*ports?\b", corpus, re.I):
            pm = re.search(r"\b(dual\s+usb|\d+\s*ports?)\b", corpus, re.I)
            if pm:
                _add_spec("Ports", pm.group(1).title(), highlight=pm.group(1).title())
        elif re.search(r"\busb\b", corpus, re.I):
            _add_spec("Ports", "USB", highlight="USB")
        if m := re.search(r"\b(\d+(?:\.\d+)?\s*(?:m|ft|cm))\b", corpus, re.I):
            _add_spec("Cable Length", m.group(1).replace(" ", ""), highlight=m.group(1))
        if re.search(r"\b(?:wireless\s+charg|magsafe|\bqi\b)\b", corpus, re.I):
            _add_spec("Charging Type", "Wireless / MagSafe", highlight="Wireless charging")
        elif re.search(r"\b(?:supervooc|super\s+fast\s+charg|pd\b|power\s+delivery|qc\s*3|quick\s+charge|fast\s+charg|mfi[\s-]?certified)\b", corpus, re.I):
            _add_spec("Charging Protocol", "Fast Charge / USB-PD", highlight="Fast Charge / PD")
        if re.search(r"\b(?:slim|compact|mini)\b", corpus, re.I):
            _add_spec("Form Factor", "Compact" if category == "power_bank" else "Compact Wall Adapter")
        elif re.search(r"\bportable\b", corpus, re.I) and category == "power_bank":
            _add_spec("Form Factor", "Portable")
        if m := re.search(r"\b(?:for|compatible\s+(?:with|model))\s+([a-z0-9\s/,-]{4,45})", corpus, re.I):
            compat = m.group(1).strip(" ,;:-|")
            if compat:
                _add_spec("Compatibility", compat[:45])
        elif re.search(r"\b(macbook|iphone|ipad|galaxy|mobile\s+phone|laptop|apple\s+watch)\b", corpus, re.I):
            devs = sorted({d.title() for d in re.findall(r"\b(?:macbook|iphone|ipad|galaxy|laptop|apple\s+watch|smartphone|mobile\s+phone)\b", corpus, re.I)})
            if devs:
                _add_spec("Compatibility", ", ".join(devs[:4]))

    # Accessories & Other electronics specs (keyboards, mice, hubs, storage, routers, cases, cables, webcams, drives)
    if category in {"accessories", "other", "pc", "printer", "monitor", "smartwatch", "tablet"}:
        if category in {"accessories", "other"}:
            if m := re.search(
                r"\b(mechanical\s+keyboard|wireless\s+keyboard|gaming\s+keyboard|magic\s+keyboard|keyboard\s+case|keyboard|"
                r"gaming\s+mouse|wireless\s+mouse|optical\s+mouse|mouse\s*pad|mouse|"
                r"usb[\s-]?c\s+hub|usb\s+hub|docking\s+station|card\s+reader|"
                r"nvme\s+ssd|external\s+ssd|internal\s+ssd|ssd|external\s+hdd|hard\s+drive|flash\s+drive|sd\s+card|microsd|"
                r"dvd\s+writer|optical\s+drive|blu[\s-]?ray\s+drive|"
                r"wi[\s-]?fi\s*[567]e?\s*router|mesh\s+router|wireless\s+lan\s+module|network\s+card|switch|router|"
                r"webcam|condenser\s+microphone|microphone|"
                r"screen\s+protector|tempered\s+glass|lens\s+protector|"
                r"silicone\s+case|tpu\s+case|jelly\s+case|hard\s+shell\s+case|protective\s+case|bumper\s+case|case|cover|sleeve|skin|"
                r"watch\s+strap|ultra\s+strap|strap|watch\s+band|"
                r"apple\s+pencil|stylus|pen|"
                r"monitor\s+stand|laptop\s+stand|floor\s+stand|stand|wall\s+mount|mount|cooling\s+pad|surge\s+protector|"
                r"hdmi\s+cable|displayport\s+cable|usb[\s-]?c\s+(?:cable|adapter|adaptor|connector)|"
                r"(?:apple\s+)?cable|adapter|adaptor|connector|staple\s+finisher|printer\s+tray|cleaner\s+kit|ear\s+gels?|"
                r"digital\s+piano|electric\s+piano|carry\s+bag|laptop\s+bag|bag|backpack)\b",
                corpus,
                re.I,
            ):
                _add_spec("Accessory Type", m.group(1).title(), highlight=m.group(1).title())
        if m := re.search(
            r"\b((?:mini\s+display\s*port|display\s*port|usb[\s-]?c|usbc|type[\s-]?c|usb[\s-]?a|usb|lightning|lighning|hdmi|dvi|vga)\s+to\s+"
            r"(?:dual\s+)?(?:mini\s+display\s*port|display\s*port|usb[\s-]?c|usbc|type[\s-]?c|usb[\s-]?a|usb|lightning|lighning|hdmi|dvi|vga|3\.5mm|rj45|ethernet))\b",
            corpus,
            re.I,
        ):
            iface = re.sub(r"\blighning\b", "Lightning", m.group(1).strip(), flags=re.I)
            _add_spec("Interface", iface, highlight=iface)
        if m := re.search(r"\b(\d{3,5}\s*dpi)\b", corpus, re.I):
            _add_spec("Sensor DPI", m.group(1).upper(), highlight=m.group(1).upper())
        if m := re.search(r"\b(\d+x\b|\d+\s*gbps|\d+\s*mbps)\b", corpus, re.I):
            _add_spec("Speed", m.group(1).upper(), highlight=m.group(1).upper())
        if m := re.search(r"\b(wi[\s-]?fi\s*[567]e?|bluetooth\s*\d?(?:\.\d)?|2\.4\s*ghz|thunderbolt\s*\d?|usb[\s-]?c|usb\s*3\.\d|usb\s*2\.0|hdmi\s*2\.\d|rgb\s+backlit|backlit)\b", corpus, re.I):
            _add_spec("Connectivity / Feature", m.group(1), highlight=m.group(1))
        if category in {"accessories", "other"}:
            if m := re.search(r"\b(aluminum|aluminium|silicone|silicon|tpu|tempered\s+glass|leather|carbon\s+fiber|polycarbonate|nylon\s+braided|abs|stainless\s+steel|titanium)\b", corpus, re.I):
                mat = "Silicone" if m.group(1).lower() == "silicon" else m.group(1).title()
                _add_spec("Material", mat, highlight=mat)
            if m := re.search(r"\b(\d+(?:\.\d+)?\s*(?:m|ft|cm))\b", title, re.I):
                _add_spec("Cable Length", m.group(1).replace(" ", ""), highlight=m.group(1))
            if m := re.search(r"\b(\d{2,4}\s*(?:gb|tb))\b", title, re.I):
                _add_spec("Capacity", m.group(1).upper(), highlight=m.group(1).upper())
            if m := re.search(r"\b(?:for\s+|compatible\s+with\s+)(iphone\s*\d{0,2}(?:\s*pro(?:\s*max)?)?|ipad(?:\s*(?:pro|air|mini))?|macbook(?:\s*(?:pro|air))?|galaxy\s*(?:s\d{2}|buds\s*\d*(?:\s*pro)?|watch\s*\d*|tab\s*[a-z0-9]+)|airpods(?:\s*(?:pro|series|\d))?|apple\s+watch(?:\s+ultra\s*\d?)?|pixel\s*\d+(?:\s*pro(?:\s*xl)?)?|mi\s*pad\s*\d*[a-z]?|samsung|apple|laptop|tablet|mobile|pc)\b", corpus, re.I):
                _add_spec("Compatibility", m.group(1).strip(), highlight=f"For {m.group(1).strip()}")
            elif m := re.search(r"\b(iphone\s*\d{1,2}(?:\s*pro(?:\s*max)?)?|galaxy\s*(?:s\d{2}|buds\s*\d*(?:\s*pro)?|watch\s*\d*)|apple\s+watch(?:\s+ultra\s*\d?)?|airpods(?:\s*(?:pro|series))?|pixel\s*\d+(?:\s*pro(?:\s*xl)?)?|macbook|ipad)\b", title, re.I):
                _add_spec("Compatibility", m.group(1).strip(), highlight=f"For {m.group(1).strip()}")

    # Universal factual baseline specs so no product ever displays an empty Technical Specifications card
    brand_val = str(record.get("brand") or "").strip()
    if brand_val and brand_val.lower() not in {"unknown", "other"} and "brand" not in existing_keys_low:
        _add_spec("Brand", brand_val)
    cat_display = {
        "phone": "Mobile Phone",
        "laptop": "Laptop",
        "pc": "Desktop PC",
        "tablet": "Tablet",
        "tv": "Television",
        "monitor": "Monitor",
        "headphones": "Headphones / Earbuds",
        "speaker": "Speaker",
        "smartwatch": "Smartwatch",
        "charger": "Charger / Power Adapter",
        "power_bank": "Power Bank",
        "printer": "Printer",
        "accessories": "Electronics Accessory",
        "other": "Consumer Electronics",
    }.get(category, category.replace("_", " ").title())
    if "product type" not in existing_keys_low and "accessory type" not in existing_keys_low and "form factor" not in existing_keys_low and "printer type" not in existing_keys_low:
        _add_spec("Product Type", cat_display)
    if "warranty" not in existing_keys_low:
        if m := re.search(r"\((\d)\s*y\)|\b(\d)\s*year\s*wa?rr?anty\b|ធានា([១២12])ឆ្នាំ", f"{title} {raw_desc}", re.I):
            yr = m.group(1) or m.group(2) or ("1" if m.group(3) in {"១", "1"} else "2")
            _add_spec("Warranty", f"{yr} Year")
    if "model" not in existing_keys_low and "item model number" not in existing_keys_low:
        sku_val = str(existing_specs.get("SKU") or "").strip()
        if sku_val and len(sku_val) <= 32:
            _add_spec("Model / SKU", sku_val)

    # Populate features ONLY when empty so explicit caller features are never overwritten
    if existing_features:
        derived_features = existing_features
    else:
        seen_hl: set[str] = set()
        derived_features = []
        for hl in extracted_highlights:
            key = hl.lower()
            if key not in seen_hl:
                seen_hl.add(key)
                derived_features.append(hl)
        # Also pull short descriptive pipe-clauses from clean description if fewer than 3 highlights
        if len(derived_features) < 3 and "|" in desc:
            for seg in desc.split("|"):
                seg_clean = seg.strip(" -·•")
                if 10 <= len(seg_clean) <= 75 and seg_clean.lower() not in title.lower():
                    if not re.search(r"\b(?:warranty|color|colour|offer|off\s*:|stock|price|falcon|add\s+\d+)\b|\$\s*\d+|\d+\s*\$", seg_clean, re.I):
                        if seg_clean.lower() not in seen_hl:
                            seen_hl.add(seg_clean.lower())
                            derived_features.append(seg_clean)
                if len(derived_features) >= 6:
                    break
        # Fallback: promote concise technical spec pairs from existing specs so non-audio items
        # with structured specs (e.g. Amazon laptops/TVs/tablets/monitors) still get useful highlights.
        if len(derived_features) < 2 and derived_specs:
            for k, v in derived_specs.items():
                k_clean = str(k).strip()
                v_clean = str(v).strip()
                if not k_clean or not v_clean or NON_TECHNICAL_SPEC_KEY_RE.match(k_clean):
                    continue
                if k_clean.lower() in {"brand", "brand name", "color", "color name", "item weight", "product dimensions", "item dimensions lxwxh", "model name", "item model number", "units", "number of items", "batteries"}:
                    continue
                if len(v_clean) > 45:
                    continue
                if any(v_clean.lower() in existing.lower() for existing in derived_features):
                    continue
                bullet = f"{k_clean}: {v_clean}"
                if bullet.lower() not in seen_hl:
                    seen_hl.add(bullet.lower())
                    derived_features.append(bullet)
                if len(derived_features) >= 4:
                    break
        derived_features = derived_features[:6]

    return derived_specs, derived_features


def catalog_category(category: str, title: str) -> str:
    """Resolve the true serving category by stripping bundle add-ons without chopping 'Kit - ...' prefixes."""
    # Split ONLY on bundle/add-on markers (never on ' - ', which truncated "Dell Kit - Alienware Keyboard" -> "Dell Kit"
    # and "Kit - Dell Dual Monitor Stand" -> "Kit").
    primary_title = re.split(
        r"\b(?:with|includes?|bundle|plus|free|w/)\b|\s\+\s|\(",
        title, maxsplit=1, flags=re.I,
    )[0].strip()

    # 1. TV category cleanup (non-TV noise and TV frames/stands/mounts)
    if category == "tv":
        if NON_TV_TITLE.search(title):
            return "other"
        is_real_tv = bool(re.search(r"\b(?:qled|oled|smart\s+tv|led\s+tv|hdtv|4k\s+the\s+frame)\b", primary_title, re.I))
        if TV_ACCESSORY_TITLE.search(primary_title) and (
            not is_real_tv or re.search(r"^(?:deco\s+tv\s+frames?|tv\s+(?:stand|mount|frame|leg)|replacement\s+leg|remote\s+control|antenna)\b", primary_title, re.I)
        ):
            return "accessories"
        return "tv"

    # 2. True wireless earbuds sold with a charging case (e.g. "SAMSUNG Galaxy Buds 2 ... Charging Case")
    if EARBUD_WITH_CASE_TITLE.search(primary_title) and not STANDALONE_CASE_FOR_RE.search(primary_title):
        if category == "accessories" and re.search(r"\bcharging\s+case\b", title, re.I):
            return "headphones"
    if category == "headphones" and re.search(r"\bcharging\s+case\b", primary_title, re.I):
        if not STANDALONE_CASE_FOR_RE.search(primary_title):
            return category

    # 3. Explicit standalone cases/covers/cleaners/protectors for devices (even in laptop/power_bank/charger/phone)
    if category != "accessories" and STANDALONE_CASE_FOR_RE.search(primary_title):
        if not re.search(r"\b(?:moto\s+g|unlocked\s+.*phone|smartphone)\b", primary_title, re.I):
            return "accessories"
    if category == "smartwatch" and WATCH_STRAP_ONLY_RE.search(primary_title):
        return "accessories"

    # 4. Standalone peripherals/stands/keyboards/mice/hubs/fans/trays/adapters (never override real primary devices)
    if category != "accessories" and STANDALONE_ACCESSORY_RE.search(primary_title):
        if not PRIMARY_DEVICE_PROTECT_RE.search(primary_title):
            return "accessories"
        # "Monitor Stand" contains "monitor" (not in PRIMARY_DEVICE_PROTECT_RE), and "Keyboard for iPad"
        # or "Desk Laptop Metal Standy" is an accessory even though it mentions the target device.
        if re.search(
            r"\b(?:(?:monitor|laptop|tablet|phone|desk|floor)\s+stands?|\bstandy\b|"
            r"(?:apple\s+)?pencil|focus\s+pen|mi\s*pad\s*\d*[a-z]?-?pen|"
            r"keyboards?\s+(?:for|mi\s*pad|ipad)|magic\s+keyboard|"
            r"tray\s+for\s+printer|paper\s+tray|staple\s+finisher|wireless\s+lan\s+module|"
            r"deskphone\s+adapter|earbuds\s+hook|beanie\s+(?:wireless\s+)?hat)\b",
            primary_title,
            re.I,
        ):
            return "accessories"

    # 5. Cross-category primary device rescue (fixes gaming monitors/laptops/headsets/tablets in pc, etc.)
    if category == "monitor" and re.search(r"\b(?:mac\s+studio|mac\s+mini|imac)\b", primary_title, re.I):
        return "pc"
    if category == "tablet" and re.search(r"\b(?:laser\s+printer|laserjet)\b", primary_title, re.I):
        return "printer"
    if category == "charger" and re.search(r"\bpower\s*banks?\b", primary_title, re.I) and not re.search(r"\bfor\b.*\bpower\s*banks?\b", primary_title, re.I):
        return "power_bank"
    if category in {"smartwatch", "pc", "phone", "tablet"} and CHARGER_PRIMARY_TITLE.search(primary_title):
        return "charger"
    if category in {"headphones", "phone"} and re.search(r"\b(?:smart\s*watch|watch\s+phone)\b", primary_title, re.I):
        return "smartwatch"
    if category in {"headphones", "pc"} and SPEAKER_PRIMARY_TITLE.search(primary_title) and not HEADPHONE_PRIMARY_TITLE.search(primary_title):
        return "speaker"
    if category == "pc":
        if STANDALONE_PC_COMPONENT_RE.search(primary_title) and not DESKTOP_PC_PROTECT_RE.search(primary_title) and not re.search(r"\b(?:gb|tb|ssd|ram|inch|\"|oled|fhd|qhd|w11|win11)\b", primary_title, re.I):
            return "accessories"
        if re.search(r"\bmonitor\b", primary_title, re.I) and not DESKTOP_PC_PROTECT_RE.search(primary_title):
            return "monitor"
        if re.search(r"\btablet\b", primary_title, re.I) and not DESKTOP_PC_PROTECT_RE.search(primary_title):
            return "tablet"
        if re.search(r"\b(?:gaming\s+)?headsets?\b", primary_title, re.I):
            return "headphones"
        if LAPTOP_IN_PC_TITLE.search(primary_title) and not DESKTOP_PC_PROTECT_RE.search(primary_title):
            return "laptop"

    return category


def parse_price(value: Any) -> float | None:
    """Parse numeric or currency-formatted prices into a clean float (USD) or None."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    else:
        match = PRICE_RE.search(str(value))
        if not match:
            return None
        try:
            num = float(match.group(1).replace(",", ""))
        except ValueError:
            return None
    if num < config.MIN_REASONABLE_PRICE_USD or num > config.MAX_REASONABLE_PRICE_USD:
        return None
    return round(num, 2)


def _infer_brand(brand: Any, title: str) -> str:
    """Keep valid brand or infer known electronics brand from product title."""
    if isinstance(brand, str) and brand.strip():
        return brand.strip()
    for canonical, pattern in BRAND_PATTERNS:
        if pattern.search(title or ""):
            return canonical
    return "Unknown"


def normalize_category(raw_category: Any, title: str = "") -> str:
    """Map raw scraped categories (29 values) onto clean canonical categories."""
    raw = str(raw_category or "").strip().lower()
    if raw in {"accessories", "pc"}:
        return raw
    title_low = (title or "").lower()

    # Special case: raw 'apple' or 'gaming' often contains specific device types in title
    if raw == "apple":
        if "iphone" in title_low:
            return "phone"
        if "macbook" in title_low:
            return "laptop"
        if "imac" in title_low or "mac mini" in title_low or "mac studio" in title_low:
            return "pc"
        if "airpods" in title_low:
            return "headphones"
        if "ipad" in title_low:
            return "tablet"
        if "watch" in title_low:
            return "smartwatch"
        if "charger" in title_low or "adapter" in title_low or "cable" in title_low:
            return "charger"
    if raw == "gaming" and ("laptop" in title_low or "notebook" in title_low or "m16" in title_low):
        return "laptop"

    return config.CATEGORY_NORMALIZATION_MAP.get(raw, "other")


def _clean_specs(specs: Any) -> dict[str, str]:
    if isinstance(specs, str):
        try:
            specs = json.loads(specs)
        except json.JSONDecodeError:
            return {}
    if not isinstance(specs, dict):
        return {}
    return {
        str(k).strip(): str(v).strip()
        for k, v in specs.items()
        if str(k).strip() and v is not None and str(v).strip()
    }


def _clean_features(features: Any) -> list[str]:
    if isinstance(features, str):
        try:
            parsed = json.loads(features)
            if isinstance(parsed, list):
                features = parsed
        except json.JSONDecodeError:
            features = [features] if features.strip() else []
    if not isinstance(features, list):
        return []
    return [str(f).strip() for f in features if f is not None and str(f).strip()]


def build_search_text(record: dict[str, Any]) -> str:
    """Construct weighted text representation of a product for IR indexing."""
    title = str(record.get("title") or "")
    brand = str(record.get("brand") or "")
    category = str(record.get("category") or "")
    raw_category = str(record.get("raw_category") or "")
    description = strip_store_boilerplate(str(record.get("description") or ""))
    specs = record.get("specs") or {}
    features = record.get("features") or []

    # Exclude review excerpts and store promo/SKU fields so negative customer reviews or
    # payment boilerplate cannot distort lexical relevance scores.
    specs_text = (
        " ".join(
            f"{k} {v}"
            for k, v in specs.items()
            if not NON_TECHNICAL_SPEC_KEY_RE.match(str(k).strip())
        )
        if isinstance(specs, dict)
        else ""
    )
    features_text = " ".join(str(f) for f in features) if isinstance(features, list) else ""

    # Give identity fields more lexical weight than incidental description matches.
    combined = " ".join(
        part
        for part in (title, title, title, brand, brand, category, category, raw_category, features_text, specs_text, description)
        if part
    )
    return " ".join(search_tokens(combined))


def clean_product_record(record: dict[str, Any]) -> dict[str, Any]:
    """Map a single raw product dictionary onto the cleaned canonical schema."""
    title = re.sub(r"\s+", " ", str(record.get("title") or "")).strip()
    description = re.sub(r"\s+", " ", str(record.get("description") or "")).strip()
    raw_category = str(record.get("category") or "other").strip().lower()
    category = normalize_category(raw_category, title=title)
    brand = _infer_brand(record.get("brand"), title=title)
    price = parse_price(record.get("price"))

    raw_rating = record.get("rating")
    try:
        rating = float(raw_rating) if raw_rating is not None else None
        if rating is not None and (math.isnan(rating) or math.isinf(rating) or not (0.0 <= rating <= 5.0)):
            rating = None
    except (TypeError, ValueError):
        rating = None

    specs = _clean_specs(record.get("specs"))
    features = _clean_features(record.get("features"))

    cleaned: dict[str, Any] = {
        "product_id": str(record["product_id"]).strip(),
        "title": title,
        "description": description,
        "brand": brand,
        "category": category,
        "raw_category": raw_category,
        "in_target_category": category in config.TARGET_CATEGORIES,
        "catalog_outlier": bool(OUTLIER_TITLE.search(title)),
        "price": price,
        "specs": specs,
        "features": features,
        "image_url": str(record.get("image_url") or "").strip(),
        "source_url": str(record.get("source_url") or "").strip(),
        "rating": rating,
        "source": str(record.get("source") or "unknown").strip(),
    }
    cleaned["search_text"] = build_search_text(cleaned)
    return cleaned


def clean_products_dataframe(
    records: list[dict[str, Any]] | pd.DataFrame,
    filter_target_categories: bool = False,
) -> pd.DataFrame:
    """Clean a collection of raw products and return a deduplicated DataFrame."""
    import pandas as pd

    if isinstance(records, pd.DataFrame):
        raw_list = records.to_dict(orient="records")
    else:
        raw_list = list(records)

    cleaned_rows = [clean_product_record(rec) for rec in raw_list if rec.get("product_id")]
    df = pd.DataFrame(cleaned_rows)
    if df.empty:
        return df

    df = df.drop_duplicates(subset=["product_id"], keep="first").reset_index(drop=True)
    if filter_target_categories:
        df = df[df["in_target_category"]].reset_index(drop=True)
    return df


def run_cleaning_pipeline(
    input_path: Path = config.RAW_PRODUCTS_PATH,
    output_jsonl: Path = config.CLEAN_PRODUCTS_PATH,
    output_csv: Path = config.CLEAN_PRODUCTS_CSV_PATH,
    filter_target_categories: bool = False,
) -> pd.DataFrame:
    """Read raw products.jsonl, clean records, and save processed JSONL + CSV."""
    import pandas as pd

    config.ensure_directories()
    if input_path == config.RAW_PRODUCTS_PATH and not input_path.exists() and config.RAW_PRODUCTS_CSV_PATH.exists():
        input_path = config.RAW_PRODUCTS_CSV_PATH
    if input_path.suffix.lower() == ".csv":
        raw_records = pd.read_csv(input_path, keep_default_na=False).to_dict(orient="records")
    else:
        raw_records = load_raw_products(input_path)
    df = clean_products_dataframe(raw_records, filter_target_categories=filter_target_categories)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for record in df.to_dict(orient="records"):
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Save flat CSV version for fast notebook inspection
    csv_df = df.copy()
    csv_df["specs"] = csv_df["specs"].map(lambda x: json.dumps(x, ensure_ascii=False))
    csv_df["features"] = csv_df["features"].map(lambda x: json.dumps(x, ensure_ascii=False))
    csv_df.to_csv(output_csv, index=False)
    return df


def load_clean_products(
    path: Path = config.CLEAN_PRODUCTS_PATH,
    auto_clean: bool = True,
) -> list[dict[str, Any]]:
    """Load cleaned product records (running the cleaner automatically if needed)."""
    if not path.exists():
        if auto_clean and (config.RAW_PRODUCTS_PATH.exists() or config.RAW_PRODUCTS_CSV_PATH.exists()):
            run_cleaning_pipeline(output_jsonl=path)
        else:
            raise FileNotFoundError(f"Cleaned products file not found: {path}")
    return load_raw_products(path)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for product cleaning."""
    parser = argparse.ArgumentParser(description="Clean raw product records into data/processed/.")
    parser.add_argument("--input", type=Path, default=config.RAW_PRODUCTS_PATH)
    parser.add_argument("--output", type=Path, default=config.CLEAN_PRODUCTS_PATH)
    parser.add_argument(
        "--target-only",
        action="store_true",
        help="Keep only the 6 core target categories (phone, laptop, pc, headphones, charger, power_bank).",
    )
    args = parser.parse_args(argv)

    df = run_cleaning_pipeline(
        input_path=args.input,
        output_jsonl=args.output,
        filter_target_categories=args.target_only,
    )
    print(f"Cleaned {len(df):,} products -> {args.output}")
    print(df["category"].value_counts().head(10).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
