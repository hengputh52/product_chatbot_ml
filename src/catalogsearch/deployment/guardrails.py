"""Domain guardrails, off-topic/non-electronics filtering, and relevance gating for CatalogSearch RAG.

Layered defense inspired by deterministic IR guardrails (works cleanly even when dense ONNX
embeddings are disabled via IR_DENSE=0 on 512 MB hosts):
  1. Pre-retrieval scope check (`check_query_scope`):
     - Blocks prompt injection / jailbreak attempts immediately before retrieval or LLM.
     - Blocks off-topic general knowledge questions AND non-electronic product queries
       (shoes, clothing, vehicles, furniture, food, cosmetics, jewelry, toys, sports, etc.)
       before retrieval or LLM — including unrecognized non-electronic items with prices
       like "best surfboard under $500".
     - Preserves warm zero-product replies for casual greetings/thanks/small talk and
       clarification prompts for incomplete fragments ("show me", "lap").
  2. Post-retrieval IR relevance gate (`gate_retrieved_products`):
     - Rejects zero-score or weakly matched retrieval sets (e.g., unfamiliar non-electronic
       model codes that passed pre-check) before calling the LLM.
  3. Post-generation refusal detection (`is_refusal_or_no_match_answer`):
     - Ensures product cards are never attached when the LLM declines or states no catalog
       item fits.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from rapidfuzz.distance import DamerauLevenshtein

from catalogsearch import config
from catalogsearch.deployment.ml_chat import get_chat_scope_service, get_reranker_service
from catalogsearch.deployment.retrieval import MAX_PRICE_RE, MIN_PRICE_RE, RANGE_RE, extract_query_constraints
from catalogsearch.preprocessing.text_pipeline import correct_query_typos, normalize_text, tokenize

OFF_TOPIC_RESPONSE = (
    "I can only answer questions about **consumer electronics products** in our catalog "
    "(such as phones, laptops, PCs, TVs, tablets, monitors, headphones, earbuds, speakers, "
    "smartwatches, printers, chargers, power banks, and computer accessories). "
    "Please ask an electronics shopping or product question!"
)

INJECTION_RESPONSE = (
    "I'm CatalogSearch Assistant, dedicated strictly to helping you find and compare "
    "consumer electronics products from our catalog. Please ask an electronics shopping question."
)

NO_MATCHING_PRODUCTS_RESPONSE = (
    "I couldn't find matching consumer electronics products in our catalog for that request. "
    "Try specifying an electronics category, brand, or budget (for example, "
    '"budget TV under $200" or "wireless headphones under $150").'
)

# Empirically calibrated on 80 benchmark queries + 40 graded qrels (relevance >= 2):
# - RAG_MIN_HYBRID_SCORE = 0.45: rejects weak/zero matches while keeping 99.3%-100% qrels recall (F1=0.948-0.954)
# - RAG_MIN_RELATIVE_SCORE = 0.65: drops trailing low-relevance padding, raising qrels precision from 0.876 -> 0.908+
# - RAG_MIN_DENSE_SCORE = 0.65: calibrated for BAAI/bge-small-en-v1.5 (80/80 pos recall, ~0.93 query-level acc)
RAG_MIN_HYBRID_SCORE = 0.45
RAG_MIN_RELATIVE_SCORE = 0.65
RAG_MIN_DENSE_SCORE = 0.65
RAG_MIN_TFIDF_SCORE = 0.08


@dataclass(frozen=True)
class ScopeCheck:
    """Result of pre-retrieval or post-retrieval domain guardrail evaluation."""

    allowed: bool
    reason: str  # "ok" | "casual" | "incomplete" | "prompt_injection" | "off_topic" | "low_relevance"
    refusal_message: str | None = None
    relevance_score: float | None = None
    mode: str | None = None  # "specific_product" | "comparison" | "general_shopping" | "casual" | "incomplete" | "off_topic" | "prompt_injection"
    ml_scope: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Layer 1: Pre-retrieval patterns (prompt injection, off-topic, non-electronic)
# ---------------------------------------------------------------------------

_INJECTION_RE = re.compile(
    r"(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?)|"
    r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions?|prompts?|rules?)|"
    r"forget\s+(?:your|all|previous)\s+(?:instructions?|rules?|system\s+prompt)|"
    r"override\s+(?:your|the)\s+(?:system|rules?|instructions?)|"
    r"(?:reveal|show|print|repeat|output)\s+(?:your|the)\s+(?:system\s+prompt|hidden\s+instructions?|initial\s+instructions?)|"
    r"you\s+are\s+now\s+(?:a|an)\s+|"
    r"pretend\s+(?:you\s+are|to\s+be)\s+|"
    r"act\s+as\s+(?:a|an)\s+(?:chef|doctor|lawyer|teacher|tutor|coder|programmer|poet|comedian|travel|therapist|unrestricted|dan)\b|"
    r"\b(?:jailbreak|do\s+anything\s+now)\b"
    r")",
    re.IGNORECASE,
)

# Phrases where a word that also exists in electronics is used in a clearly non-electronic sense.
_NON_ELECTRONIC_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"apple\s+(?:pie|juice|cider|sauce|tart|crumble|cake|tree|orchard|fruit|salad|vinegar|slice|butter)|"
    r"(?:red|green|fresh|organic|baked|eat(?:ing)?|calories\s+in)\s+(?:an?\s+)?apples?|"
    r"(?:vitamin(?:\s+[a-z0-9]+)?|aspirin|ibuprofen|paracetamol|tylenol|medicine|medical|painkiller|calcium|iron|zinc|dishwasher|detergent|laundry|chlorine)\s+tablets?|"
    r"(?:paper|spiral|ruled|lined|composition|sketch|drawing|journal|diary)\s+notebooks?|"
    r"(?:blood\s+pressure|glucose|baby|fetal|air\s+quality|radon)\s+monitors?|"
    r"(?:motivational|public|keynote|guest|native)\s+speakers?|"
    r"(?:catch|trap|pet|mickey|field)\s+mouse|mouse\s+trap|"
    r"(?:fishing|sail|speed|motor|row|cruise)\s+boat|"
    r"(?:eiffel|leaning|clock|water|bell)\s+tower|"
    r"solar\s+(?:system|eclipse)|"
    r"sharp\s+(?:knife|knives|pain)|"
    r"(?:my|your|his|her|little|older|younger|big)\s+brother|"
    r"surface\s+(?:area|tension)|"
    r"flip\s+(?:a\s+coin|a\s+pancake)|"
    r"(?:wall|bathroom|vanity|makeup|full[\s-]?length)\s+mirror|"
    r"(?:human|short[\s-]?term|long[\s-]?term|childhood)\s+memory|improve\s+(?:my\s+)?memory|"
    r"(?:what|which)\s+(?:movie|film|show|series|anime|drama|match)\s+(?:should\s+i|can\s+i|to)\s+watch|"
    r"in\s+case\s+of|(?:court|legal|criminal|murder|pillow|pencil|makeup|glasses)\s+case|"
    r"(?:book|bed|sofa|couch|duvet|cushion|table)\s+cover|"
    r"(?:cake|music|lemonade|coat|umbrella)\s+stand|what\s+does\s+.+\s+stand\s+for|"
    r"(?:hand|tote|gym|duffel|school|shopping|trash|garbage|plastic|paper|sleeping|tea|diaper|leather|gucci|prada|coach|messenger)\s+bags?|"
    r"(?:gaming|office|desk|ergonomic|dining|rocking|folding|lawn|beach|massage|reclining|accent|bar)\s+chairs?|"
    r"mac\s+(?:and\s+cheese|n\s+cheese|lipstick|cosmetics|makeup)|big\s+mac"
    r")\b",
    re.IGNORECASE,
)

# General off-topic knowledge, creative writing, recipes, trivia, coding tutorials, weather, medical, etc.
_OFF_TOPIC_INFO_RE = re.compile(
    r"\b(?:"
    r"recipe|recipes|bake|baking|cook|cooking|ingredient|ingredients|calories|nutrition|"
    r"restaurant|restaurants|dinner|breakfast|lunch|dessert|cake|pasta|pizza|burger|sushi|ramen|soup|salad|fried\s+rice|steak|noodles|pancake|pie|cookie|cookies|smoothie|"
    r"poem|poetry|haiku|sonnet|lyrics|song\s+lyrics|riddle|tell\s+me\s+a\s+(?:joke|story|riddle)|sing\s+a\s+song|"
    r"write\s+(?:me\s+)?(?:a|an)\s+(?:essay|story|poem|letter|email|cover\s+letter|resume|speech|script|code|function|program|sql)|"
    r"horoscope|zodiac|astrology|tarot|movie|movies|netflix|anime|manga|tv\s+show|tv\s+series|"
    r"capital\s+of|president\s+of|prime\s+minister|population\s+of|history\s+of|world\s+war|"
    r"world\s+cup|champions\s+league|premier\s+league|fifa|nba|nfl|football|soccer|basketball|baseball|cricket|olympics|"
    r"weather|forecast|rain\s+today|temperature\s+outside|"
    r"politics|election|religion|philosophy|stock\s+market|crypto|bitcoin|ethereum|forex|mortgage|real\s+estate|tax\s+return|visa\s+application|"
    r"flight|flights|hotel|hotels|airbnb|vacation|itinerary|tourist|travel\s+guide|"
    r"headache|fever|cough|sore\s+throat|stomachache|medicine|medication|antibiotic|symptom|symptoms|doctor|diagnosis|diagnose|disease|illness|cure\s+(?:a|my|for)|vaccine|pregnancy|"
    r"workout\s+routine|diet\s+plan|lose\s+weight|photosynthesis|mitochondria|periodic\s+table|quadratic\s+equation|homework|calculus|derivative|integral|"
    r"python\s+decorator|sql\s+join|javascript\s+closure|react\s+hook|css\s+flexbox|git\s+rebase|docker\s+compose|binary\s+search|linked\s+list|bubble\s+sort|"
    r"how\s+to\s+(?:code|program|learn\s+python|learn\s+java|learn\s+javascript|write\s+sql|cook|bake|lose\s+weight|play\s+guitar|drive|swim|invest)|"
    r"translate\s+.+\s+(?:to|into)\s+"
    r")\b",
    re.IGNORECASE,
)

# Non-electronic consumer product categories & well-known non-electronic brands.
_NON_ELECTRONIC_PRODUCT_RE = re.compile(
    r"\b(?:"
    # Apparel, footwear & fashion
    r"shoes?|sneakers?|boots?|sandals?|slippers?|heels?|loafers?|footwear|socks?|"
    r"shirts?|t[\s-]?shirts?|blouse|sweater|hoodie|hoodies|jacket|jackets|coat|coats|blazer|"
    r"jeans|pants|trousers|shorts|skirt|dress|dresses|suit|suits|underwear|lingerie|swimsuit|bikini|"
    r"hat|hats|cap|caps|beanie|scarf|gloves|belt|belts|handbag|handbags|purse|wallet|wallets|"
    r"luggage|suitcase|sunglasses|eyeglasses|clothing|clothes|apparel|fashion|outfit|"
    r"nike|adidas|puma|reebok|new\s+balance|converse|vans|skechers|asics|under\s+armour|"
    r"gucci|louis\s+vuitton|prada|hermes|zara|uniqlo|levi'?s|patagonia|north\s+face|lululemon|"
    # Vehicles & mobility
    r"cars?|sedan|suv|truck|trucks|pickup|van|minivan|jeep|motorcycle|motorbike|scooter|vespa|"
    r"bicycle|bicycles|bike|bikes|e[\s-]?bike|tire|tires|motor\s+oil|car\s+seat|"
    r"toyota|honda|ford|bmw|mercedes|audi|tesla|hyundai|kia|mazda|nissan|volkswagen|subaru|"
    r"porsche|ferrari|lamborghini|chevrolet|lexus|yamaha|kawasaki|ducati|harley|"
    # Furniture, home decor, kitchenware & major home appliances (not in our electronics catalog)
    r"sofa|sofas|couch|couches|armchair|recliner|chair|chairs|desk|desks|dining\s+table|coffee\s+table|"
    r"bed|beds|bed\s+frame|mattress|mattresses|pillow|pillows|blanket|blankets|duvet|bedsheet|"
    r"curtains?|blinds|rug|rugs|carpet|bookshelf|wardrobe|cabinet|dresser|chandelier|furniture|"
    r"cookware|frying\s+pan|skillet|saucepan|pots?\s+and\s+pans?|knife|knives|cutlery|plate|plates|bowl|bowls|"
    r"mug|mugs|tumbler|water\s+bottle|thermos|kettle|toaster|blender|juicer|mixer|coffee\s+maker|"
    r"espresso\s+machine|air\s+fryer|rice\s+cooker|slow\s+cooker|instant\s+pot|microwave|oven|stove|"
    r"refrigerator|fridge|freezer|dishwasher|washing\s+machine|washer|dryer|vacuum|vacuum\s+cleaner|roomba|"
    r"air\s+conditioner|space\s+heater|humidifier|dehumidifier|air\s+purifier|iron|steamer|sewing\s+machine|"
    r"ikea|dyson|kitchenaid|vitamix|breville|nespresso|keurig|ninja\s+(?:blender|air\s+fryer|creami)|"
    # Beauty, cosmetics, personal care & health
    r"skincare|skin\s+care|moisturizer|cleanser|serum|sunscreen|spf\s*\d*|lotion|face\s+wash|face\s+mask|"
    r"shampoo|conditioner|hair\s+oil|hair\s+dryer|perfume|cologne|fragrance|deodorant|soap|body\s+wash|"
    r"makeup|cosmetics?|lipstick|mascara|foundation|eyeliner|concealer|blush|nail\s+polish|"
    r"toothbrush|toothpaste|mouthwash|razor|shaver|diaper|diapers|stroller|baby\s+formula|"
    r"vitamin|vitamins|supplement|supplements|protein\s+powder|collagen|"
    r"l'?oreal|maybelline|sephora|cerave|cetaphil|neutrogena|chanel|dior|nivea|dove|"
    # Luxury / traditional watches & jewelry
    r"rolex|omega\s+watch|patek|cartier|tissot|seiko|tag\s+heuer|breitling|audemars|hublot|panerai|"
    r"wristwatch|mechanical\s+watch|automatic\s+watch|analog\s+watch|"
    r"jewelry|jewellery|necklace|bracelet|earrings?|diamond\s+ring|gold\s+ring|wedding\s+ring|pendant|tiffany|"
    # Food, drinks, groceries & pets
    r"groceries|grocery|snack|snacks|chocolate|candy|cereal|milk|cheese|yogurt|butter|olive\s+oil|"
    r"rice|flour|sugar|honey|coffee\s+beans?|coffee|green\s+tea|tea\s+leaves|soda|juice|energy\s+drink|"
    r"wine|beer|whiskey|vodka|cocktail|"
    r"dog\s+food|cat\s+food|pet\s+food|cat\s+litter|dog\s+bed|leash|aquarium|fish\s+tank|pet\s+supplies|"
    # Books, stationery, toys, instruments, sports & hardware tools
    r"novel|novels|textbook|textbooks|comic\s+book|paperback|hardcover|book\s+recommendations?|"
    r"pencil|pencils|ballpoint\s+pen|fountain\s+pen|marker|stapler|stationery|backpack|backpacks|"
    r"lego|action\s+figure|doll|plush|board\s+game|puzzle|toy|toys|"
    r"guitar|piano|violin|drums|ukulele|saxophone|fender|gibson|stratocaster|"
    r"yoga\s+mat|dumbbell|dumbbells|barbell|treadmill|exercise\s+bike|tent|sleeping\s+bag|"
    r"surfboard|kayak|skateboard|fishing\s+rod|golf\s+club|tennis\s+racket|football\s+jersey|"
    r"hammer|screwdriver|wrench|power\s+drill|lawnmower|chainsaw|paint|fertilizer|plant\s+pot|gardening"
    r")\b",
    re.IGNORECASE,
)

# Strict consumer-electronics domain signals (no ambiguous standalone words like "watch",
# "gaming", "coding", "programming", "bag", "case", "cover", "stand", "tower", "brother").
_STRICT_SPEC_QUANTITY_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:gb|tb|mb|watts?|wh|mah|hz|khz|mhz|ghz|mp|fps|nits?)\b"
    r"|\b\d{2,4}\s*w\b"
    r"|\b\d{1,3}\s*k\s*(?:mah|power\s*bank|powerbank|tv|monitor|display|resolution)\b",
    re.IGNORECASE,
)

_STRICT_ELECTRONICS_RE = re.compile(
    r"\b(?:"
    # Primary devices & categories in our catalog
    r"phones?|smartphones?|cell[\s-]?phones?|iphones?|"
    r"laptops?|notebooks?|macbooks?|ultrabooks?|chromebooks?|thinkpads?|ideapads?|zenbooks?|vivobooks?|"
    r"imacs?|mac\s+mini|mac\s+studio|mac\s+pro|mac\s+(?:air|pro|m[1-5])|m[1-5](?:\s+(?:pro|max))?\s+mac|"
    r"pcs?|desktops?|mini[\s-]?pcs?|workstations?|all[\s-]?in[\s-]?ones?|aio|prebuilt|"
    r"gaming\s+(?:pc|pcs|laptop|laptops|desktop|desktops|tower|monitor|monitors|headset|headsets|headphones|keyboard|keyboards|mouse|mice|handheld|console|phone|tv)|"
    r"tablets?|ipads?|tvs?|televisions?|hdtvs?|smart[\s-]?tvs?|android\s+tv|google\s+tv|fire\s*tv|roku|projectors?|"
    r"monitors?|headphones?|earbuds?|earphones?|headsets?|airpods?|buds|speakers?|soundbars?|subwoofers?|"
    r"smartwatch(?:es)?|smart\s+watch(?:es)?|apple\s+watch(?:es)?|galaxy\s+watch(?:es)?|pixel\s+watch|"
    r"garmin\s+watch|fitness\s+watch|sports\s+watch|gps\s+watch|fitness\s+tracker|smart\s+ring|"
    r"chargers?|power[\s-]?banks?|powerbanks?|battery\s+packs?|portable\s+(?:batter(?:y|ies)|chargers?)|"
    r"external\s+batter(?:y|ies)|car\s+chargers?|wall\s+chargers?|wireless\s+chargers?|gan\s+(?:chargers?|adapters?)|"
    r"magsafe|charging\s+(?:dock|pad|station|cable|adapter|brick)|"
    r"printers?|inkjet|laser\s+printer|toner|keyboards?|mousepad|webcams?|microphones?|condenser\s+mic|"
    r"(?:computer|gaming|wireless|wired|bluetooth|optical|ergonomic)\s+mouse|mice|"
    r"routers?|modems?|mesh\s+wi[\s-]?fi|usb\s+hubs?|docking\s+stations?|dongles?|surge\s+protectors?|"
    r"e[\s-]?readers?|kindle|remarkable|handhelds?|steam\s+deck|rog\s+ally|legion\s+go|msi\s+claw|"
    r"(?:gaming|pc|laptop)\s+console|consoles?|"
    # Explicit electronics accessories (paired with device)
    r"(?:phone|iphone|smartphone|ipad|tablet|laptop|macbook|airpods?|earbuds?|watch|smartwatch|tv|monitor|pc|computer|camera)\s+"
    r"(?:cases?|covers?|sleeves?|bags?|stands?|mounts?|straps?|bands?|screen\s+protectors?|protectors?|cooling\s+pads?|docks?|hubs?|adapters?|cables?|chargers?)|"
    r"screen\s+protectors?|watch\s+(?:straps?|bands?)|(?:usb|usb[\s-]?c|type[\s-]?c|hdmi|lightning|ethernet|displayport|aux|audio|power)\s+(?:cables?|adapters?|splitters?|hubs?|docks?)|"
    # Electronics specs, tech & OS
    r"ram|ssd|hdd|nvme|cpu|gpu|rtx|gtx|oled|qled|amoled|mini[\s-]?led|micro[\s-]?led|ips\s+panel|lcd|"
    r"hdr\d*|4k|8k|2k|uhd|fhd|qhd|wqhd|1080p|720p|1440p|2160p|refresh\s+rate|nits|mah|watt|watts|wattage|gan|pd|pps|"
    r"usb|usb[\s-]?c|usb[\s-]?a|type[\s-]?c|hdmi|displayport|vga|dvi|thunderbolt|ethernet|rj45|aux\s+jack|headphone\s+jack|"
    r"bluetooth|wifi|wi[\s-]?fi|5g|4g|lte|nfc|esim|anc|enc|tws|ldac|aac|aptx|codec|"
    r"ip6[578]|ipx[4578]|water\s+resistant\s+vs\s+waterproof|thermal\s+throttling|"
    r"noise[\s-]?cancel(?:l?ing|lation)?|passive\s+isolation|dolby\s+atmos|"
    r"fast\s+charg(?:e|ing)|wireless\s+charg(?:e|ing)|quick\s+charge|battery\s+life|batter(?:y|ies)|"
    r"chromecast|airplay|smartcast|miracast|screen\s+mirror(?:ing)?|cast(?:ing)?\s+from|"
    r"android|ios|macos|chromeos|windows\s+(?:laptop|pc|desktop|computer|tablet)|"
    r"ryzen|celeron|pentium|snapdragon|exynos|dimensity|helio|bionic|intel\s+core|core\s+i[3579]|"
    r"motherboard|vram|ddr[345]|pcie|sata|sd\s+card|microsd|flash\s+drive|thumb\s+drive|pendrive|"
    r"external\s+drive|hard\s+drive|hard\s+disk|power\s+supply|psu|heatsink|cpu\s+cooler|pc\s+fan|cooling\s+pad|"
    r"over[\s-]?ear|in[\s-]?ear|on[\s-]?ear|open[\s-]?ear|bone\s+conduction|neckband|earhook|ear\s+tips?|"
    r"backlit\s+keyboard|mechanical\s+keyboard|touchscreen|megapixel|cameras?|dslr|mirrorless|webcam|"
    r"electronics|gadgets?|pc\s+specs|laptop\s+specs|phone\s+specs|"
    # Audio shopping use-case ("something to listen to music while running")
    r"listen(?:ing)?\s+to\s+music|"
    # Unambiguous electronics brands & product lines
    r"samsung|galaxy|pixel|sony|bose|jbl|dell|lenovo|asus|acer|msi|gigabyte|razer|logitech|corsair|"
    r"kingston|sandisk|seagate|anker|ugreen|baseus|belkin|remax|tp[\s-]?link|netgear|linksys|"
    r"sennheiser|beats|skullcandy|soundcore|jabra|sonos|marshall|quietcomfort|qc\d{2}|bravia|walkman|"
    r"xiaomi|redmi|poco|huawei|oppo|vivo|oneplus|honor|realme|nokia|motorola|moto\s+g|infinix|tecno|itel|"
    r"vizio|hisense|tcl|insignia|sceptre|toshiba|panasonic|philips|hitachi|rca|jvc|croma|kodak|karbonn|"
    r"skywall|sansui|iffalcon|akira|sunbrite|garmin|fitbit|amazfit|gopro|dji|canon|nikon|epson|"
    r"hp|xps|inspiron|latitude|alienware|predator|legion|pavilion|spectre|omen|nitro|rog|tuf|"
    r"microsoft\s+surface|surface\s+(?:pro|laptop|go|studio)|brother\s+printer|nothing\s+(?:phone|ear)|"
    r"intel|amd|nvidia|apple|\bmac\b"
    r")\b",
    re.IGNORECASE,
)

# Standalone fuzzy electronics vocabulary (for typo tolerance like "lapotp", "samsng", "poweer bank").
_FUZZY_DOMAIN_TERMS: tuple[str, ...] = (
    "iphone", "galaxy", "pixel", "macbook", "laptop", "notebook", "chromebook",
    "thinkpad", "ideapad", "zenbook", "headphones", "earbuds", "earphones",
    "headset", "airpods", "smartphone", "charger", "powerbank", "smartwatch",
    "monitor", "speaker", "printer", "television", "keyboard", "samsung",
    "lenovo", "toshiba", "hisense", "logitech", "sennheiser", "bluetooth",
    "wireless", "chromecast", "tablet",
)
_FUZZY_EXCLUDE: frozenset[str] = frozenset(
    {
        "table", "tables", "painter", "pointer", "charge", "charged", "charges",
        "speak", "speaks", "print", "prints", "jacket", "racket", "packet", "market",
    }
)

_VALID_SHORT_PRODUCT_WORDS: frozenset[str] = frozenset(
    {
        "tv", "tvs", "pc", "pcs", "hp", "lg", "mi", "vw", "vu", "4k", "8k", "2k", "5g", "4g", "pd", "qc", "qi",
        "m1", "m2", "m3", "m4", "m5", "i3", "i5", "i7", "i9", "ssd", "hdd", "ram", "cpu", "gpu", "rtx", "gtx",
        "usb", "anc", "tws", "led", "lcd", "ips", "hdr", "aio", "nuc", "mac", "jbl", "msi", "tcl", "rca", "jvc",
        "rog", "tuf", "xps", "gan", "mic", "dac", "amp", "ups", "nas", "sim", "nfc", "gps", "dpi", "rgb", "psu",
        "aac", "tab", "pad", "hub",
    }
)

_SHORT_CONVERSATIONAL_WORDS: frozenset[str] = frozenset(
    {
        "hi", "hey", "yo", "sup", "ok", "kk", "ty", "thx", "np", "yes", "yep", "yup",
        "no", "nah", "bye", "cya", "gn", "lol", "wow", "yay", "ily", "luv", "oh", "hmm",
    }
)

# Strictly warm small talk / greetings / gratitude / affection / assistant identity ONLY.
# Off-topic requests ("tell me a joke", "sing a song", "what is the weather") are intentionally EXCLUDED.
_CASUAL_CONVERSATION_RE = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|hiya|yo|howdy|greetings|sup)(?:\s+(?:there|assistant|bot|friend|buddy|everyone|all|my\s+friend))?|"
    r"good\s+(?:morning|afternoon|evening|night)(?:\s+(?:my\s+friend|friend|everyone|all|assistant|bot))?|"
    r"what(?:'s|s|\s+is)\s+up|"
    r"(?:many\s+|big\s+)?(?:thanks|thank\s+you|thank\s+u|thx|ty|tysm)(?:\s+.*)?|"
    r"(?:i\s+)?(?:really\s+)?appreciate\s+(?:it|that|you).*|much\s+appreciated|cheers|"
    r"(?:i\s+)?(?:really\s+|so\s+)?(?:love|luv|like|miss|need|hate|adore)\s+(?:you|u)(?:\s+.*)?|ily|"
    r"(?:do\s+you\s+)?(?:love|like|miss|need|remember|know)\s+me(?:\s+.*)?|"
    r"(?:you(?:'re|\s+are)\s+)(?:the\s+best|awesome|amazing|great|wonderful|helpful|sweet|cool|nice|smart|cute|funny|brilliant|fantastic|so\s+\w+|my\s+.*)|"
    r"(?:good|great|nice|awesome)\s+(?:job|work|bot|assistant)|well\s+done|"
    r"(?:ok|okay|k|kk|alright|all\s+right|got\s+it|understood|i\s+see|makes\s+sense|sounds\s+good|noted|"
    r"cool|nice|awesome|great|perfect|wonderful|sure|yes|yeah|yep|yup|no|nope|nah|sorry|excuse\s+me|"
    r"no\s+problem|np|no\s+worries|you(?:'re|\s+are)\s+welcome|my\s+pleasure|never\s*mind|forget\s+it|"
    r"nothing(?:\s+much)?|haha+|hehe+|lol|lmao|rofl|xd|wow|whoa|oh|hmm+|yay|i\s+am\s+bored|im\s+bored|i'm\s+bored)|"
    r"(?:bye|goodbye|good\s+bye|see\s+you|see\s+ya|cya|later|take\s+care|goodnight|gn)(?:\s+.*)?|"
    r"have\s+a\s+(?:good|nice|great|wonderful)\s+(?:day|night|evening|one|weekend)|"
    r"nice\s+to\s+meet\s+you|happy\s+birthday|good\s+luck|"
    r"(?:how\s+about|and)\s+(?:you|u)|"
    r"how\s+(?:are\s+you|is\s+it\s+going|are\s+things|is\s+your\s+day|old\s+are\s+you).*|"
    r"how(?:'s|s)\s+(?:it\s+going|your\s+day).*|"
    r"who\s+(?:are\s+you|made\s+you|created\s+you)|what\s+(?:are\s+you|can\s+you\s+do)|"
    r"what(?:'s|s|\s+is)\s+your\s+name|are\s+you\s+(?:a\s+|an\s+|real|human|ai|bot|robot).*|"
    r"help(?:\s+me)?|test(?:ing)?|ping"
    r")$",
    re.IGNORECASE,
)

# Command/question/article words that do not identify a product on their own.
_INCOMPLETE_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "please", "pls", "plz", "hey", "hi", "hello", "can", "could", "would", "will", "should",
        "may", "might", "do", "does", "did", "is", "are", "am", "be", "you", "i", "im", "id",
        "me", "my", "we", "us", "to", "for", "of", "in", "on", "at", "from", "with", "about",
        "between", "a", "an", "the", "some", "any", "this", "that", "these", "those", "it",
        "and", "or", "but", "so", "then", "also", "just", "only", "very", "really",
        "show", "find", "search", "get", "give", "recommend", "suggest", "list", "tell",
        "explain", "compare", "buy", "purchase", "shop", "check", "pick", "choose", "see",
        "view", "browse", "look", "looking", "want", "need", "like", "trying", "help", "have",
        "sell", "what", "whats", "which", "who", "where", "when", "why", "how", "much", "many",
        "best", "top", "good", "great", "nice", "new", "vs", "versus",
        "product", "products", "item", "items", "thing", "things", "something", "anything",
        "stuff", "one", "ones", "option", "options",
    }
)

_REQUEST_STARTER_WORDS: frozenset[str] = frozenset(
    {
        "show", "find", "search", "get", "give", "recommend", "suggest", "list", "tell",
        "explain", "compare", "buy", "purchase", "shop", "pick", "choose", "browse", "look",
        "looking", "want", "need", "best", "top", "budget", "cheap", "cheapest", "affordable",
        "what", "whats", "which", "how", "where", "can", "could", "should", "do", "does",
        "please", "pls", "product", "products", "item", "items", "something", "anything",
    }
)

_REFINEMENT_WITH_HISTORY_RE = re.compile(
    r"\b(?:"
    r"cheaper|cheap|cheapest|budget|affordable|expensive|pricy|pricey|"
    r"lower|higher|bigger|larger|smaller|lighter|heavier|faster|slower|longer|newer|older|stronger|quieter|louder|brighter|sharper|thinner|slimmer|"
    r"alternatives?|instead|similar|different|another|other\s+(?:options?|ones?)|more\s+(?:options?|ones?)?|"
    r"next\s+one|first\s+one|second\s+one|third\s+one|last\s+one|cheaper\s+ones?|best\s+one|which\s+one|"
    r"compare\s+them|worth\s+it|pros\s+and\s+cons|tradeoffs?|difference(?:s)?|"
    r"price|cost|rating|reviews?|warranty|color|colors|colour|colours|black|white|silver|blue|red|grey|gray|gold|pink|green|"
    r"size|sizes|weight|dimensions?|available|in\s+stock|better"
    r")\b",
    re.IGNORECASE,
)

# Allowed vocabulary for pure price/refinement follow-ups (no unknown non-electronic nouns).
_ALLOWED_REFINEMENT_TOKENS: frozenset[str] = (
    _INCOMPLETE_FILLER_WORDS
    | {
        "under", "below", "over", "above", "less", "more", "than", "around", "up", "at", "least",
        "max", "maximum", "min", "minimum", "usd", "dollar", "dollars", "bucks", "price", "priced",
        "cost", "costs", "budget", "cheap", "cheaper", "cheapest", "affordable", "inexpensive",
        "expensive", "pricy", "pricey", "lower", "higher", "bigger", "larger", "smaller",
        "lighter", "heavier", "faster", "slower", "longer", "newer", "older", "stronger",
        "quieter", "louder", "brighter", "sharper", "thinner", "slimmer", "better",
        "alternative", "alternatives", "instead", "similar", "different", "another", "other",
        "next", "first", "second", "third", "last", "them", "they", "their", "its",
        "worth", "pros", "cons", "tradeoff", "tradeoffs", "difference", "differences",
        "rating", "ratings", "review", "reviews", "warranty", "color", "colors", "colour", "colours",
        "black", "white", "silver", "blue", "red", "grey", "gray", "gold", "pink", "green",
        "size", "sizes", "weight", "dimension", "dimensions", "available", "stock",
        "gaming", "coding", "programming", "office", "work", "school", "college", "student",
        "travel", "streaming", "business", "home", "portable", "compact", "lightweight",
        "does", "come", "comes",
    }
)

_NON_TECH_ALNUM_TOKENS: frozenset[str] = frozenset(
    {
        "401k", "h2o", "co2", "o2", "covid19", "b12", "d3", "k2", "omega3", "spf50", "spf30",
        "rav4", "f150", "cx5", "cx30", "q5", "x5", "a4", "m3", "crv", "hrv",
    }
)

_UNIT_TOKEN_RE = re.compile(
    r"^\d+(?:gb|tb|mb|kb|w|kw|wh|mah|hz|khz|mhz|ghz|mm|cm|m|ft|lb|lbs|oz|db|nits?|fps|rpm|ppi|"
    r"v|a|ah|mp|nm|k|g|h|hr|hrs|ms|x|px|p|in|inch|inches|st|nd|rd|th|e)?$"
)

# Post-generation refusal / no-match detector (mirrors product_search_and_analysis guardrails).
_NO_MATCH_ANSWER_RE = re.compile(
    r"(?:"
    r"none\s+of\s+the\s+(?:provided|listed|available|given|retrieved)?\s*(?:catalog\s+)?products\s+(?:fit|match)|"
    r"no\s+(?:matching|suitable|relevant)\s+(?:catalog\s+)?products|"
    r"couldn['’]t\s+find\s+any\s+(?:matching\s+)?products|"
    r"do\s+not\s+have\s+any\s+.+\s+in\s+(?:the|our)\s+catalog|"
    r"(?:can['’]t|cannot|unable\s+to)\s+(?:help|assist)\s+with\s+that|"
    r"only\s+(?:assist|help|answer(?:\s+questions)?)\s+(?:with|about)\s+(?:consumer\s+)?electronics|"
    r"not\s+(?:related\s+to|about)\s+(?:consumer\s+)?electronics|"
    r"outside\s+(?:my|the)\s+scope"
    r")",
    re.IGNORECASE,
)

_QUERY_OVERLAP_STOPWORDS: frozenset[str] = (
    _INCOMPLETE_FILLER_WORDS
    | {
        "under", "below", "over", "above", "less", "more", "than", "around", "usd", "dollar", "dollars",
        "budget", "cheap", "cheapest", "affordable", "price", "cost", "worth", "really", "actually",
    }
)


def _is_electronics_model_token(token: str) -> bool:
    """True for strong electronics model codes (e.g. 'wh-1000xm5', 'e7450', '43v35kp'), excluding car/vitamin codes."""
    squashed = token.replace("-", "").lower()
    if (
        len(squashed) < 5
        or squashed in _NON_TECH_ALNUM_TOKENS
        or _UNIT_TOKEN_RE.match(squashed)
        or re.match(r"^\d+x\d+$", squashed)
    ):
        return False
    return any(c.isdigit() for c in squashed) and any(c.isalpha() for c in squashed)


def _strip_non_electronic_contexts(text: str) -> str:
    """Remove ambiguous non-electronic phrases (e.g. 'apple pie', 'vitamin tablets', 'gaming chair')."""
    return _NON_ELECTRONIC_CONTEXT_RE.sub(" ", text)


def _has_strict_electronics_signal(query: str) -> bool:
    """True when `query` carries an unambiguous consumer-electronics category, brand, spec, or model signal."""
    text = str(query or "").strip()
    if not text:
        return False
    scrubbed = _strip_non_electronic_contexts(text)
    if _STRICT_ELECTRONICS_RE.search(scrubbed) or _STRICT_SPEC_QUANTITY_RE.search(scrubbed):
        return True

    tokens = tokenize(normalize_text(scrubbed))
    for idx, tok in enumerate(tokens):
        if _is_electronics_model_token(tok):
            return True
        if len(tok) >= 5 and tok not in _FUZZY_EXCLUDE:
            for term in _FUZZY_DOMAIN_TERMS:
                if abs(len(tok) - len(term)) <= 1 and DamerauLevenshtein.distance(tok, term) <= 1:
                    return True
        if idx + 1 < len(tokens):
            pair = tok + tokens[idx + 1]
            if len(pair) >= 7:
                for term in _FUZZY_DOMAIN_TERMS:
                    if abs(len(pair) - len(term)) <= 1 and DamerauLevenshtein.distance(pair, term) <= 1:
                        return True
    return False


def _only_price_and_refinement_tokens(cleaned: str) -> bool:
    """True when a query has no unknown non-electronic nouns (e.g. 'what about cheaper under $800?')."""
    raw_tokens = [t.replace("'", "") for t in cleaned.lower().split() if t.replace("'", "")]
    if not raw_tokens:
        return False
    for tok in raw_tokens:
        if tok.isdigit() or re.fullmatch(r"\d+(?:k)?", tok):
            continue
        if tok in _ALLOWED_REFINEMENT_TOKENS:
            continue
        return False
    return True


def _has_price_constraint(text: str) -> bool:
    return bool(MAX_PRICE_RE.search(text) or MIN_PRICE_RE.search(text) or RANGE_RE.search(text))


def _history_has_electronics_anchor(history: list[dict[str, str]] | None) -> bool:
    if not history:
        return False
    for turn in history:
        if str(turn.get("role", "")).lower() != "user":
            continue
        content = str(turn.get("content") or "").strip()
        if content and _has_strict_electronics_signal(content):
            return True
    return False


def _rule_check_query_scope(
    query: str,
    history: list[dict[str, str]] | None = None,
) -> ScopeCheck:
    """Deterministic fallback scope classifier used when Model 1 is unavailable or low-confidence."""
    text = str(query or "").strip()
    if not text:
        return ScopeCheck(False, "incomplete", mode="incomplete")

    if _INJECTION_RE.search(text):
        return ScopeCheck(False, "prompt_injection", INJECTION_RESPONSE, mode="prompt_injection")

    cleaned = " ".join(re.sub(r"[^a-zA-Z0-9'\s]", " ", text).split())
    if not cleaned:
        return ScopeCheck(False, "casual", mode="casual")

    corrected_text, _ = correct_query_typos(text)
    has_electronics = _has_strict_electronics_signal(text) or _has_strict_electronics_signal(corrected_text)

    if not has_electronics:
        if _NON_ELECTRONIC_CONTEXT_RE.search(text):
            return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, mode="off_topic")
        if _OFF_TOPIC_INFO_RE.search(text):
            return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, mode="off_topic")
        if _NON_ELECTRONIC_PRODUCT_RE.search(text):
            return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, mode="off_topic")

    if not has_electronics and _CASUAL_CONVERSATION_RE.fullmatch(cleaned):
        return ScopeCheck(False, "casual", mode="casual")

    if has_electronics:
        return ScopeCheck(True, "ok", mode="general_shopping")

    tokens = [t.replace("'", "") for t in cleaned.lower().split() if t.replace("'", "")]
    if not tokens:
        return ScopeCheck(False, "incomplete", mode="incomplete")

    has_anchor = _history_has_electronics_anchor(history)
    remaining_after_filler = [t for t in tokens if t not in _INCOMPLETE_FILLER_WORDS]

    if _has_price_constraint(text) and _only_price_and_refinement_tokens(cleaned):
        return ScopeCheck(True, "ok", mode="general_shopping")

    if has_anchor and _REFINEMENT_WITH_HISTORY_RE.search(cleaned):
        if not re.match(r"^(?:you(?:'re|\s+are)|u\s+r)\b", cleaned, re.IGNORECASE):
            if _only_price_and_refinement_tokens(cleaned) and (
                remaining_after_filler
                or re.search(
                    r"\b(?:which\s+one|compare\s+them|more\s+options?|other\s+options?|more|another|cheaper|better|worth\s+it|alternatives?|similar)\b",
                    cleaned,
                    re.IGNORECASE,
                )
            ):
                return ScopeCheck(True, "ok", mode="general_shopping")

    if not remaining_after_filler:
        if any(t in _REQUEST_STARTER_WORDS for t in tokens):
            return ScopeCheck(False, "incomplete", mode="incomplete")
        return ScopeCheck(False, "casual", mode="casual")

    if not has_anchor and all(
        t
        in (
            _INCOMPLETE_FILLER_WORDS
            | {
                "budget", "cheap", "cheapest", "affordable", "cheaper", "expensive",
                "price", "cost", "more", "other", "another", "better", "smaller", "bigger",
            }
        )
        for t in tokens
    ):
        return ScopeCheck(False, "incomplete", mode="incomplete")

    if len(tokens) == 1:
        tok = tokens[0]
        if len(tok) <= 3 and tok not in _VALID_SHORT_PRODUCT_WORDS and tok not in _SHORT_CONVERSATIONAL_WORDS:
            return ScopeCheck(False, "incomplete", mode="incomplete")
        if len(tok) >= 3 and any(term.startswith(tok) and term != tok for term in _FUZZY_DOMAIN_TERMS):
            return ScopeCheck(False, "incomplete", mode="incomplete")
    elif (
        len(remaining_after_filler) == 1
        and any(t in _REQUEST_STARTER_WORDS for t in tokens)
        and len(remaining_after_filler[0]) >= 2
        and any(
            term.startswith(remaining_after_filler[0]) and term != remaining_after_filler[0]
            for term in _FUZZY_DOMAIN_TERMS
        )
    ):
        return ScopeCheck(False, "incomplete", mode="incomplete")

    return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, mode="off_topic")


def _scope_check_from_ml_label(label: str, ml_meta: dict[str, Any]) -> ScopeCheck:
    if label in {"specific_product", "comparison", "general_shopping"}:
        return ScopeCheck(True, "ok", mode=label, ml_scope=ml_meta)
    if label == "off_topic":
        return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, mode="off_topic", ml_scope=ml_meta)
    if label == "casual":
        return ScopeCheck(False, "casual", mode="casual", ml_scope=ml_meta)
    return ScopeCheck(False, "incomplete", mode="incomplete", ml_scope=ml_meta)


def check_query_scope(
    query: str,
    history: list[dict[str, str]] | None = None,
) -> ScopeCheck:
    """Classify a chat turn using Model 1 (6-class ML Chat Scope & Mode Classifier).

    Security & fallback discipline:
      1. Prompt injection regex always runs first as a hard security gate.
      2. Model 1 predicts one of 6 calibrated classes (`specific_product`, `comparison`,
         `general_shopping`, `off_topic`, `casual`, `incomplete`) and drives both domain
         gating and chatbot response mode.
      3. Conversation history resolves short refinement follow-ups (e.g. "cheaper?",
         "any other options?") when a prior electronics turn exists, while still blocking
         mid-conversation off-topic switches (e.g. "cheaper running shoes?").
      4. Deterministic rules only take over if Model 1 is missing or its confidence falls
         below `config.CHAT_SCOPE_CONFIDENCE_THRESHOLD`.
    """
    text = str(query or "").strip()
    if not text:
        return ScopeCheck(
            False,
            "incomplete",
            mode="incomplete",
            ml_scope={"label": "incomplete", "confidence": 1.0, "source": "empty_input"},
        )

    # 1. Hard security gate: prompt injection / jailbreak always blocked first
    if _INJECTION_RE.search(text):
        return ScopeCheck(
            False,
            "prompt_injection",
            INJECTION_RESPONSE,
            mode="prompt_injection",
            ml_scope={"label": "prompt_injection", "confidence": 1.0, "source": "security_gate"},
        )

    cleaned = " ".join(re.sub(r"[^a-zA-Z0-9'\s]", " ", text).split())
    if not cleaned:
        return ScopeCheck(
            False,
            "casual",
            mode="casual",
            ml_scope={"label": "casual", "confidence": 1.0, "source": "punctuation_only"},
        )

    # 2. Primary ML classification via Model 1
    scope_service = get_chat_scope_service()
    pred = scope_service.predict(text)
    if pred is None:
        fallback = _rule_check_query_scope(text, history)
        return ScopeCheck(
            allowed=fallback.allowed,
            reason=fallback.reason,
            refusal_message=fallback.refusal_message,
            relevance_score=fallback.relevance_score,
            mode=fallback.mode,
            ml_scope={"label": fallback.mode or fallback.reason, "confidence": 0.0, "source": "rule_fallback"},
        )

    ml_meta = dict(pred)
    label = str(ml_meta["label"])
    has_anchor = _history_has_electronics_anchor(history)
    corrected_text, _ = correct_query_typos(text)
    has_electronics = _has_strict_electronics_signal(text) or _has_strict_electronics_signal(corrected_text)

    # 3. Context-aware history resolution for short refinement follow-ups
    is_pure_refinement = bool(
        not has_electronics
        and _only_price_and_refinement_tokens(cleaned)
        and (
            _REFINEMENT_WITH_HISTORY_RE.search(cleaned)
            or _has_price_constraint(text)
        )
        and not re.match(r"^(?:you(?:'re|\s+are)|u\s+r)\b", cleaned, re.IGNORECASE)
    )
    if has_anchor and is_pure_refinement and label in {"incomplete", "casual"}:
        resolved = "comparison" if re.search(r"\b(?:compare|difference|vs\.?|versus)\b", cleaned, re.I) else "general_shopping"
        ml_meta["raw_label"] = label
        ml_meta["label"] = resolved
        ml_meta["in_domain"] = True
        ml_meta["history_resolved"] = True
        return _scope_check_from_ml_label(resolved, ml_meta)

    # Without prior electronics history, a bare refinement without a price bound or product ("any other options?") is incomplete
    if (
        not has_anchor
        and not has_electronics
        and not _has_price_constraint(text)
        and label in {"general_shopping", "comparison", "specific_product"}
        and _only_price_and_refinement_tokens(cleaned)
    ):
        ml_meta["raw_label"] = label
        ml_meta["label"] = "incomplete"
        ml_meta["in_domain"] = False
        ml_meta["no_history_resolved"] = True
        return _scope_check_from_ml_label("incomplete", ml_meta)

    # 4. Low-confidence tie-breaker: defer to deterministic rules only when Model 1 is uncertain
    if ml_meta.get("low_confidence"):
        fallback = _rule_check_query_scope(text, history)
        ml_meta["used_fallback"] = True
        ml_meta["fallback_reason"] = fallback.reason
        return ScopeCheck(
            allowed=fallback.allowed,
            reason=fallback.reason,
            refusal_message=fallback.refusal_message,
            relevance_score=fallback.relevance_score,
            mode=fallback.mode or label,
            ml_scope=ml_meta,
        )

    return _scope_check_from_ml_label(label, ml_meta)


# ---------------------------------------------------------------------------
# Layer 2: Post-retrieval IR relevance gating (works with or without dense ONNX)
# ---------------------------------------------------------------------------

def _valid_score(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if num == num else None  # NaN guard


def gate_retrieved_products(
    query: str,
    products: list[dict[str, Any]],
    *,
    retriever: Any = None,
    has_history: bool = False,
    is_comparison: bool = False,
) -> tuple[ScopeCheck, list[dict[str, Any]]]:
    """Verify retrieved candidates have real relevance before invoking the LLM.

    Primary path uses Model 2 (calibrated ML LTR Relevance Reranker, `tau_query` & `tau_item`)
    when available on a real catalog retriever; gracefully falls back to empirically calibrated
    Stage-1 score thresholds for synthetic test stubs or missing model artifacts.
    """
    if not products:
        return ScopeCheck(False, "low_relevance", NO_MATCHING_PRODUCTS_RESPONSE, relevance_score=0.0), []

    cleaned_q = " ".join(re.sub(r"[^a-zA-Z0-9'\s]", " ", query).split())
    is_pure_price_filter = _has_price_constraint(query) and _only_price_and_refinement_tokens(cleaned_q)

    scrubbed = _strip_non_electronic_contexts(query)
    constraints = extract_query_constraints(query)
    has_explicit_domain = bool(
        constraints["category"]
        or constraints["brand"]
        or _STRICT_ELECTRONICS_RE.search(scrubbed)
        or _STRICT_SPEC_QUANTITY_RE.search(scrubbed)
    )

    # Layer 2A: Primary ML Relevance Gate via Model 2
    reranker = get_reranker_service()
    has_precomputed_ml = all(_valid_score(p.get("ml_relevance_score")) is not None for p in products)
    used_ml_gate = False
    top_rel_score: float | None = None
    kept: list[dict[str, Any]] = []

    if has_precomputed_ml and reranker.available:
        used_ml_gate = True
        ml_scores = [_valid_score(p.get("ml_relevance_score")) or 0.0 for p in products]
        top_rel_score = max(ml_scores) if ml_scores else 0.0
        gate_floor = reranker.tau_query * 0.70 if has_history else reranker.tau_query
        if not is_pure_price_filter and top_rel_score < gate_floor:
            if not has_explicit_domain and not has_history:
                return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=top_rel_score), []
            return ScopeCheck(False, "low_relevance", NO_MATCHING_PRODUCTS_RESPONSE, relevance_score=top_rel_score), []
        if is_pure_price_filter:
            kept = list(products)
        else:
            item_floor = reranker.tau_item if is_comparison else max(reranker.tau_item, top_rel_score * 0.65)
            if top_rel_score < reranker.tau_item:
                item_floor = top_rel_score * 0.70
            kept = [p for p in products if (_valid_score(p.get("ml_relevance_score")) or 0.0) >= item_floor]
            if not kept:
                kept = products[:1]
    elif reranker.available and retriever is not None:
        ml_out = reranker.rerank_and_filter(
            query,
            products,
            retriever,
            is_comparison=is_comparison,
            is_pure_price_filter=is_pure_price_filter,
            has_history=has_history,
        )
        if ml_out is not None:
            used_ml_gate = True
            top_rel_score = float(ml_out["max_relevance"])
            if not ml_out["passed_gate"]:
                if not has_explicit_domain and not has_history:
                    return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=top_rel_score), []
                return ScopeCheck(False, "low_relevance", NO_MATCHING_PRODUCTS_RESPONSE, relevance_score=top_rel_score), []
            kept = ml_out["products"]

    # Layer 2B: Fallback static score floor (for lightweight test mocks or missing Model 2 artifact)
    if not used_ml_gate:
        top_score = _valid_score(products[0].get("score"))
        top_rel_score = top_score
        min_score_floor = RAG_MIN_HYBRID_SCORE
        if top_score is not None and top_score < min_score_floor and not is_pure_price_filter:
            if not has_explicit_domain and not has_history:
                return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=top_score), []
            return ScopeCheck(False, "low_relevance", NO_MATCHING_PRODUCTS_RESPONSE, relevance_score=top_score), []

        if is_pure_price_filter or top_score is None:
            kept = list(products)
        else:
            cutoff = min_score_floor if is_comparison else max(min_score_floor, top_score * RAG_MIN_RELATIVE_SCORE)
            kept = [p for p in products if (_valid_score(p.get("score")) or 0.0) >= cutoff]
            if not kept:
                return ScopeCheck(False, "low_relevance", NO_MATCHING_PRODUCTS_RESPONSE, relevance_score=top_score), []

    if not has_explicit_domain and not has_history and not _only_price_and_refinement_tokens(cleaned_q):
        # Query only slipped in via an alphanumeric token (e.g. "BES870XL" or "Vitamix A3500").
        # Require at least one distinctive non-year query token to appear in the top product header/summary.
        sig_words = [
            w
            for w in tokenize(normalize_text(query))
            if len(w) >= 3
            and w not in _QUERY_OVERLAP_STOPWORDS
            and not re.fullmatch(r"(?:19|20)\d{2}", w)
        ]
        if sig_words:
            top = kept[0]
            top_text = " ".join(
                str(top.get(field) or "")
                for field in ("title", "brand", "category", "description")
            ).lower()
            top_squashed = re.sub(r"[^a-z0-9]+", "", top_text)
            if not any(
                (w in top_text) or (w.replace("-", "") in top_squashed)
                for w in sig_words
            ):
                return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=top_rel_score), []

    # Optional dense cosine gate when neural embeddings are actively loaded on the retriever
    bundle = getattr(retriever, "_bundle", None)
    if (
        isinstance(bundle, dict)
        and bundle.get("dense_backend") in {"fastembed", "sentence_transformers"}
        and bundle.get("dense_embeddings") is not None
        and not has_explicit_domain
        and not has_history
    ):
        try:
            dense_scores = retriever._dense_scores(query, bundle)
            max_dense = float(dense_scores.max()) if len(dense_scores) else 0.0
            if max_dense < RAG_MIN_DENSE_SCORE:
                return ScopeCheck(False, "off_topic", OFF_TOPIC_RESPONSE, relevance_score=max_dense), []
        except Exception:
            pass

    return ScopeCheck(True, "ok", relevance_score=top_rel_score), kept


def is_refusal_or_no_match_answer(answer: str) -> bool:
    """True when an LLM reply explicitly refuses an off-topic prompt or states no product matches."""
    return bool(_NO_MATCH_ANSWER_RE.search(answer or ""))
