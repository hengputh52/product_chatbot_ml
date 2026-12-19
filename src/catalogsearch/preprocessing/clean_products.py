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
ACCESSORY_TITLE = re.compile(r"\b(?:cases?|covers?|sleeves?|screen protectors?|lens protectors?)\b", re.I)
TV_ACCESSORY_TITLE = re.compile(
    r"\b(?:tv\s+stands?|tv\s+mounts?|wall\s+mounts?|tv\s+frames?|tv\s+legs?|replacement\s+leg|remote\s+controls?|antennas?)\b",
    re.I,
)
NON_TV_TITLE = re.compile(
    r"\b(?:socks|batman|joker|tv\s+series|television\s+series|microwave\s+oven)\b",
    re.I,
)


def catalog_category(category: str, title: str) -> str:
    # A phone sold with a case is still a phone. Examine the primary item first.
    primary_title = re.split(
        r"\b(?:with|includes?|bundle|plus|free)\b|\s\+\s|\s[-|]\s|\(",
        title, maxsplit=1, flags=re.I,
    )[0]
    # Wireless buds are often sold with a charging case. An accessory-only
    # listing typically identifies itself as a replacement, cover, or case for a device.
    if category == "headphones" and re.search(r"\bcharging case\b", primary_title, re.I):
        if not re.search(r"\breplacement\b|\bcase (?:for|cover)\b", primary_title, re.I):
            return category
    if category == "tv":
        if NON_TV_TITLE.search(title):
            return "other"
        if TV_ACCESSORY_TITLE.search(primary_title):
            return "accessories"
    if category in {"apple", "phone", "smartphone", "tablet", "laptop", "headphones"} and ACCESSORY_TITLE.search(primary_title):
        return "accessories"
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
    description = str(record.get("description") or "")
    specs = record.get("specs") or {}
    features = record.get("features") or []

    specs_text = " ".join(f"{k} {v}" for k, v in specs.items()) if isinstance(specs, dict) else ""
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
