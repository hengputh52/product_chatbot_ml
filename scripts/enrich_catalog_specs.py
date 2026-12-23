"""Generate reproducible factual spec & overview enrichment overrides for sparse catalog listings.

Targets branded products in data/raw/products.csv whose original scraped descriptions contained
only store payment/promo text or minimal fragments, while keeping data/raw/products.csv untouched.

Outputs:
  - data/processed/catalog_enrichment.json (loaded automatically by clean_products & build_indices)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from catalogsearch import config

# Verified manufacturer specs & factual Overviews for sparse commercial listings whose raw CSV
# descriptions contained only store payment/Khmer promo text or minimal fragments.
CURATED_CATALOG_ENRICHMENT: dict[str, dict[str, Any]] = {
    # ---- Headphones & Earbuds ----
    "angkor_meas:14395": {
        "specs": {
            "Audio Chip": "Apple H2 chip",
            "Noise Cancellation": "Active Noise Cancellation & Adaptive Audio",
            "Battery Life": "Up to 6h single charge (with ANC), up to 30h with charging case",
            "Water Resistance": "IP54 dust, sweat, and water resistant",
            "Bluetooth": "Bluetooth 5.3",
            "Audio Tech": "Personalized Spatial Audio, Adaptive EQ, Conversation Awareness",
            "Charging": "MagSafe Charging Case (USB-C)",
            "Form Factor": "True Wireless Earbuds",
        },
        "overview": (
            "The Apple AirPods Pro 2 (USB-C) are true wireless in-ear earbuds powered by the Apple H2 chip, "
            "delivering Active Noise Cancellation, Adaptive Audio, Transparency mode, and Personalized Spatial Audio. "
            "They provide up to 6 hours of listening time on a single charge with ANC enabled (up to 30 hours with the "
            "USB-C MagSafe Charging Case) and carry an IP54 dust, sweat, and water resistance rating."
        ),
    },
    "angkor_meas:14924": {
        "specs": {
            "Battery Life": "Up to 9h single charge, up to 40h with charging case",
            "Bluetooth": "Bluetooth 5.3",
            "Water Resistance": "IP54 dust and splash resistant",
            "Charging": "USB-C fast charging (10 min for 3h playback)",
            "Weight": "3.8g per earbud",
            "Form Factor": "True Wireless Earbuds",
        },
        "overview": (
            "The Huawei FreeBuds SE 2 are lightweight true wireless earbuds designed for all-day comfort at 3.8g per bud. "
            "They feature Bluetooth 5.3, IP54 dust and splash resistance, and up to 9 hours of playback per charge "
            "(up to 40 hours total with the USB-C charging case)."
        ),
    },
    "angkor_meas:22712": {
        "specs": {
            "Battery Life": "Up to 9h single charge, up to 42h with charging case",
            "Bluetooth": "Bluetooth 5.4",
            "Water Resistance": "IP54 dust and splash resistant",
            "Charging": "USB-C fast charging",
            "Form Factor": "True Wireless Earbuds",
        },
        "overview": (
            "The Huawei FreeBuds SE 3 are compact true wireless earbuds with Bluetooth 5.4 connectivity and IP54 "
            "dust and splash resistance. They deliver up to 9 hours of listening per charge and up to 42 hours total "
            "with the USB-C charging case."
        ),
    },
    "angkor_meas:21432": {
        "specs": {
            "Driver Size": "11mm quad-magnet dynamic driver + planar diaphragm tweeter",
            "Noise Cancellation": "Intelligent Dynamic Active Noise Cancellation",
            "Battery Life": "Up to 6.5h single charge (4.5h with ANC), up to 33h with charging case",
            "Water Resistance": "IP54 dust and splash resistant",
            "Audio Tech": "Hi-Res Audio Wireless, LDAC, L2HC",
            "Bluetooth": "Bluetooth 5.2 (Dual-device connection)",
            "Charging": "USB-C / Wireless Charging Case",
            "Form Factor": "True Wireless Earbuds",
        },
        "overview": (
            "The Huawei FreeBuds Pro 4 are flagship dual-driver true wireless earbuds pairing an 11mm dynamic driver "
            "with a planar tweeter for Hi-Res LDAC/L2HC audio. They feature Intelligent Dynamic ANC, IP54 protection, "
            "and up to 6.5 hours of single-charge playback (up to 33 hours with the USB-C/wireless charging case)."
        ),
    },
    "angkor_meas:20190": {
        "specs": {
            "Driver Size": "14.2mm titanium-coated stepped driver",
            "Battery Life": "Up to 8h single charge, up to 30h with charging case",
            "Bluetooth": "Bluetooth 5.3 (Dual Connection)",
            "Water Resistance": "IP54 dust and water resistant",
            "Charging": "USB-C",
            "Form Factor": "Open-Ear True Wireless Earbuds",
        },
        "overview": (
            "The Nothing Ear (open) are open-ear true wireless earbuds engineered for situational awareness and "
            "all-day stability with a 14.2mm titanium-coated driver. They offer Bluetooth 5.3 with Dual Connection, "
            "IP54 dust and water resistance, and up to 8 hours per charge (30 hours with the USB-C case)."
        ),
    },
    "angkor_meas:21789": {
        "specs": {
            "Audio Chip": "Sony Integrated Processor V2",
            "Driver Size": "8.4mm Dynamic Driver X",
            "Noise Cancellation": "Active Noise Cancellation & Auto Ambient Sound",
            "Battery Life": "Up to 5.5h with ANC (8h ANC off), up to 21h with charging case",
            "Water Resistance": "IPX4 splash resistant",
            "Audio Tech": "LDAC, Hi-Res Audio Wireless, DSEE Extreme",
            "Bluetooth": "Bluetooth 5.3 (Multipoint)",
            "Charging": "USB-C",
            "Form Factor": "True Wireless Earbuds",
        },
        "overview": (
            "The Sony LinkBuds Fit are lightweight ANC true wireless earbuds powered by Sony's Integrated Processor V2 "
            "and 8.4mm Dynamic Driver X with LDAC Hi-Res Audio support. They offer Auto Ambient Sound, Bluetooth 5.3 "
            "multipoint, IPX4 splash resistance, and up to 5.5 hours of ANC playback (21 hours total with the case)."
        ),
    },
    "angkor_meas:22744": {
        "specs": {
            "Driver Size": "12.4mm titanium-coated dynamic driver",
            "Battery Life": "Up to 12h single charge, up to 54h with charging case",
            "Bluetooth": "Bluetooth 5.4",
            "Water Resistance": "IP55 dust and water resistant",
            "Charging": "USB-C fast charging",
            "Form Factor": "True Wireless Earbuds",
        },
        "overview": (
            "The Oppo Enco Buds3 Pro are long-endurance true wireless earbuds featuring a 12.4mm titanium-coated "
            "dynamic driver, Bluetooth 5.4, and IP55 dust and water resistance. They deliver up to 12 hours of playback "
            "on a single charge and up to 54 hours total with the USB-C charging case."
        ),
    },
    "angkor_meas:23961": {
        "specs": {
            "Driver Size": "12.4mm dynamic driver",
            "Battery Life": "Up to 9.5h single charge, up to 48h with charging case",
            "Bluetooth": "Bluetooth 5.4",
            "Water Resistance": "IP55 dust and water resistant",
            "Charging": "USB-C",
            "Form Factor": "True Wireless Earbuds",
        },
        "overview": (
            "The Oppo Enco Buds3 are true wireless earbuds equipped with 12.4mm dynamic drivers, Bluetooth 5.4, and "
            "IP55 dust and water resistance, offering up to 9.5 hours per charge and up to 48 hours with the charging case."
        ),
    },
    "angkor_meas:14536": {
        "specs": {
            "Connectivity": "Wired (3.5mm Headphone Plug)",
            "Controls": "Inline remote & built-in microphone",
            "Form Factor": "In-Ear Earphones",
        },
        "overview": (
            "Apple EarPods (3.5mm) are wired in-ear earphones contoured to ear geometry with an inline remote for "
            "volume, playback, and hands-free calls over a standard 3.5mm audio jack."
        ),
    },
    "angkor_meas:20854": {
        "specs": {
            "Connectivity": "Wired (Lightning Connector)",
            "Controls": "Inline remote & built-in microphone",
            "Compatibility": "iPhone, iPad, iPod with Lightning port",
            "Form Factor": "In-Ear Earphones",
        },
        "overview": (
            "Apple EarPods with Lightning Connector are wired in-ear earphones designed for Lightning-equipped "
            "iPhones and iPads, featuring an inline remote and microphone for music and call control."
        ),
    },
    "angkor_meas:24740": {
        "specs": {
            "Connectivity": "Wired (USB-C)",
            "Sound Profile": "Tuned by AKG (2-way 11mm woofer + 8mm tweeter)",
            "Controls": "Inline remote & built-in microphone",
            "Form Factor": "In-Ear Earphones",
        },
        "overview": (
            "Samsung USB-C Earphones tuned by AKG feature 2-way speakers with a built-in DAC for balanced stereo sound "
            "over USB-C, paired with an inline remote and microphone."
        ),
    },
    "angkor_meas:18445": {
        "specs": {
            "Connectivity": "Wired (3.5mm Audio Jack)",
            "Controls": "Inline remote & built-in microphone",
            "Form Factor": "In-Ear Earphones",
        },
        "overview": (
            "Original Samsung 3.5mm wired in-ear earphones featuring a standard 3.5mm connector with inline playback "
            "controls and microphone for everyday listening and calls."
        ),
    },
    # ---- Speakers ----
    "angkor_meas:14884": {
        "specs": {
            "Driver Size": "120mm woofer + dual 20mm tweeters",
            "Output Power": "50W RMS",
            "Battery Life": "Up to 8 hours",
            "Bluetooth": "Bluetooth 5.2",
            "Sound Profile": "Automatic self-tuning acoustics, built-in dual mics",
            "Form Factor": "Portable Home Wireless Speaker",
        },
        "overview": (
            "The Harman Kardon Onyx Studio 8 is a 50W RMS portable home Bluetooth speaker with a 120mm woofer, dual "
            "20mm tweeters, and automatic room self-tuning. It includes an anodized aluminum carry handle, Bluetooth 5.2, "
            "dual microphones for conference calls, and up to 8 hours of battery playback."
        ),
    },
    "angkor_meas:15161": {
        "specs": {
            "Output Power": "80W RMS (AC mode) / 60W RMS (Battery mode)",
            "Sound Profile": "JBL Original Pro Sound, PartyBoost",
            "Battery Life": "Up to 24 hours",
            "Water Resistance": "IPX7 waterproof",
            "Bluetooth": "Bluetooth 5.1",
            "Ports": "USB-A powerbank output, 3.5mm AUX",
            "Form Factor": "Portable Boombox Speaker",
        },
        "overview": (
            "The JBL Boombox 2 delivers powerful JBL Original Pro Sound with up to 80W RMS output, deep bass, and "
            "PartyBoost multi-speaker pairing. Built with IPX7 waterproofing, Bluetooth 5.1, a built-in USB powerbank, "
            "and up to 24 hours of battery life for all-day outdoor playback."
        ),
    },
    "angkor_meas:19484": {
        "specs": {
            "Driver Size": "3-way system (subwoofer + dual midranges + dual tweeters)",
            "Output Power": "180W RMS (AC mode) / 136W RMS (Battery mode)",
            "Sound Profile": "JBL Original Pro Sound, PartyBoost",
            "Battery Life": "Up to 24 hours",
            "Water Resistance": "IP67 dustproof and waterproof",
            "Bluetooth": "Bluetooth 5.3",
            "Form Factor": "Portable Boombox Speaker",
        },
        "overview": (
            "The JBL Boombox 3 upgrades to a 3-way acoustic architecture with a dedicated subwoofer for richer bass "
            "and lower distortion. It features IP67 dustproof and waterproof protection, Bluetooth 5.3, PartyBoost, "
            "and up to 24 hours of playtime."
        ),
    },
    "angkor_meas:15170": {
        "specs": {
            "Output Power": "100W RMS",
            "Sound Profile": "JBL Original Pro Sound with dynamic lightshow",
            "Battery Life": "Up to 10 hours",
            "Water Resistance": "IPX4 splashproof",
            "Bluetooth": "Bluetooth 5.1 (plus USB & AUX input)",
            "Included Accessories": "Digital wireless microphone",
            "Form Factor": "Portable Party Speaker",
        },
        "overview": (
            "The JBL PartyBox Encore delivers 100W RMS of JBL Original Pro Sound paired with a beat-synced lightshow "
            "and a digital wireless microphone for karaoke. It offers IPX4 splash resistance, Bluetooth 5.1, and up to "
            "10 hours of built-in battery playtime."
        ),
    },
    "angkor_meas:17732": {
        "specs": {
            "Sound Profile": "Sound Diffusion Processor, Extra Bass",
            "Battery Life": "Up to 16 hours",
            "Water Resistance": "IP67 waterproof and dustproof",
            "Bluetooth": "Bluetooth 5.3",
            "Charging": "USB-C",
            "Form Factor": "Compact Portable Wireless Speaker",
        },
        "overview": (
            "The Sony SRS-XB100 is an ultra-compact portable wireless speaker featuring Sony's Sound Diffusion "
            "Processor for wide, punchy audio. It offers IP67 dustproof and waterproof durability, Bluetooth 5.3, "
            "hands-free calling, USB-C charging, and up to 16 hours of battery life."
        ),
    },
    "angkor_meas:18265": {
        "specs": {
            "Output Power": "4.2W RMS",
            "Sound Profile": "JBL Pro Sound, Auracast multi-speaker pairing",
            "Battery Life": "Up to 7 hours (+2h with Playtime Boost)",
            "Water Resistance": "IP67 waterproof and dustproof",
            "Bluetooth": "Bluetooth 5.3",
            "Charging": "USB-C",
            "Form Factor": "Ultra-Portable Wireless Speaker",
        },
        "overview": (
            "The JBL Go 4 is a pocket-sized waterproof speaker with 4.2W JBL Pro Sound, Bluetooth 5.3 with Auracast "
            "stereo pairing, IP67 dustproof and waterproof durability, USB-C charging, and up to 7 hours of battery life."
        ),
    },
    "angkor_meas:18344": {
        "specs": {
            "Output Power": "7W RMS",
            "Sound Profile": "JBL Pro Sound, Auracast multi-speaker pairing",
            "Battery Life": "Up to 12 hours (+3h with Playtime Boost)",
            "Water Resistance": "IP67 waterproof and dustproof",
            "Bluetooth": "Bluetooth 5.3",
            "Charging": "USB-C",
            "Form Factor": "Clip-On Portable Wireless Speaker",
        },
        "overview": (
            "The JBL Clip 5 is an ultra-portable Bluetooth 5.3 speaker with a redesigned wide integrated carabiner "
            "for clipping onto bags or straps. It delivers 7W RMS JBL Pro Sound, IP67 dustproof and waterproof rating, "
            "Auracast pairing, and up to 12 hours of playtime."
        ),
    },
    # ---- Smartwatches ----
    "angkor_meas:17485": {
        "specs": {
            "Display": "1.6\" AMOLED",
            "Battery Life": "Up to 13 days",
            "Water Resistance": "5 ATM & IP68",
            "Health Sensors": "Heart Rate, SpO2, Sleep Tracking, 100+ Workouts",
            "Connectivity": "Bluetooth 5.3",
            "Body Material": "Aluminum frame",
        },
        "overview": (
            "The Samsung Galaxy Fit3 is a lightweight aluminum fitness band featuring a 1.6-inch AMOLED display, "
            "5 ATM and IP68 water resistance, comprehensive heart-rate, SpO2, and sleep tracking, and up to 13 days "
            "of battery life on a single charge."
        ),
    },
    "angkor_meas:22999": {
        "specs": {
            "Display": "1.82\" AMOLED (Sapphire Glass)",
            "Battery Life": "Up to 10 days",
            "Water Resistance": "5 ATM & IP6X (40m freediving support)",
            "GPS": "Built-in dual-band Sunflower GPS",
            "Health Sensors": "ECG, Heart Rate, SpO2, Sleep Tracking",
            "Connectivity": "Bluetooth 5.2, NFC",
        },
        "overview": (
            "The Huawei Watch Fit 4 Pro combines an ultra-slim titanium alloy bezel and sapphire glass with a bright "
            "1.82-inch AMOLED display, dual-band GPS, ECG and health monitoring, 5 ATM water resistance, and up to "
            "10 days of battery life."
        ),
    },
    # ---- Phones ----
    "angkor_meas:14750": {
        "specs": {
            "Screen Size": "6.7\"",
            "Display Tech": "PLS LCD FHD+ (90Hz)",
            "Processor": "Qualcomm Snapdragon 680",
            "RAM": "6GB (with RAM Plus up to 12GB)",
            "Storage": "128GB (microSD expandable)",
            "Camera": "50MP main + 2MP macro + 2MP depth / 13MP front",
            "Battery": "5000mAh",
            "Fast Charging": "25W",
            "Network": "4G LTE",
            "Operating System": "Android",
        },
        "overview": (
            "The Samsung Galaxy A05s features a 6.7-inch 90Hz FHD+ display powered by the Snapdragon 680 processor "
            "with 128GB expandable storage. It includes a 50MP triple rear camera system and a 5,000mAh battery with "
            "25W fast charging."
        ),
    },
    "angkor_meas:14757": {
        "specs": {
            "Screen Size": "6.5\"",
            "Display Tech": "Super AMOLED FHD+ (120Hz)",
            "Processor": "Samsung Exynos 1280",
            "RAM": "8GB",
            "Storage": "256GB (microSD expandable)",
            "Camera": "50MP OIS main + 8MP ultrawide + 2MP macro / 13MP front",
            "Battery": "5000mAh",
            "Fast Charging": "25W",
            "Network": "5G",
            "Operating System": "Android",
        },
        "overview": (
            "The Samsung Galaxy A25 5G pairs a vibrant 6.5-inch 120Hz Super AMOLED display with the Exynos 1280 5G "
            "chipset, 8GB RAM, and 256GB storage. Highlights include a 50MP OIS main camera, stereo speakers, and a "
            "5,000mAh battery supporting 25W fast charging."
        ),
    },
    "angkor_meas:15117": {
        "specs": {
            "Screen Size": "6.1\"",
            "Display Tech": "Super Retina XDR OLED",
            "Processor": "Apple A16 Bionic",
            "Camera": "48MP Main + 12MP Ultra Wide / 12MP TrueDepth front",
            "Network": "5G",
            "Water Resistance": "IP68",
            "Ports": "USB-C, MagSafe wireless charging",
            "Operating System": "iOS",
        },
        "overview": (
            "The Apple iPhone 15 features a 6.1-inch Super Retina XDR OLED display with Dynamic Island, powered by the "
            "A16 Bionic chip. It includes a 48MP main camera with 2x optical-quality telephoto, USB-C connectivity, "
            "5G support, and IP68 water resistance."
        ),
    },
    "angkor_meas:23284": {
        "specs": {
            "Screen Size": "6.7\"",
            "Display Tech": "Super Retina XDR OLED (120Hz ProMotion)",
            "Processor": "Apple A17 Pro",
            "Camera": "48MP Main + 12MP Ultra Wide + 12MP 5x Telephoto",
            "Network": "5G",
            "Water Resistance": "IP68",
            "Ports": "USB-C (USB 3 10Gb/s), MagSafe",
            "Operating System": "iOS",
        },
        "overview": (
            "The Apple iPhone 15 Pro Max features a titanium design with a 6.7-inch 120Hz ProMotion Super Retina XDR "
            "display and the A17 Pro chip. It adds a 48MP pro camera system with a 5x optical telephoto lens, USB-C "
            "with USB 3 transfer speeds, and IP68 water resistance."
        ),
    },
    "angkor_meas:19702": {
        "specs": {
            "Screen Size": "6.3\"",
            "Display Tech": "Super Retina XDR OLED (120Hz ProMotion)",
            "Processor": "Apple A18 Pro",
            "Camera": "48MP Fusion + 48MP Ultra Wide + 12MP 5x Telephoto",
            "Network": "5G",
            "Water Resistance": "IP68",
            "Ports": "USB-C (USB 3), MagSafe, Camera Control",
            "Operating System": "iOS",
        },
        "overview": (
            "The Apple iPhone 16 Pro features a Grade 5 titanium frame, a 6.3-inch 120Hz ProMotion OLED display, and "
            "the Apple A18 Pro chip. It offers dual 48MP Fusion and Ultra Wide cameras, a 5x telephoto lens, Camera "
            "Control, USB-C, and IP68 water resistance."
        ),
    },
    "angkor_meas:20921": {
        "specs": {
            "Screen Size": "6.1\"",
            "Display Tech": "Super Retina XDR OLED",
            "Processor": "Apple A18",
            "Camera": "48MP Fusion + 12MP Ultra Wide",
            "Network": "5G (Dual Physical SIM)",
            "Water Resistance": "IP68",
            "Ports": "USB-C, MagSafe, Action Button & Camera Control",
            "Operating System": "iOS",
        },
        "overview": (
            "The Apple iPhone 16 (Dual SIM) features a 6.1-inch Super Retina XDR OLED display, the Apple A18 chip, "
            "a 48MP Fusion camera with Macro photography, Action Button, Camera Control, USB-C, 5G, and IP68 water resistance."
        ),
    },
    "angkor_meas:20923": {
        "specs": {
            "Screen Size": "6.1\"",
            "Display Tech": "Super Retina XDR OLED",
            "Processor": "Apple A18",
            "Camera": "48MP Fusion + 12MP Ultra Wide",
            "Network": "5G",
            "Water Resistance": "IP68",
            "Ports": "USB-C, MagSafe, Action Button & Camera Control",
            "Operating System": "iOS",
        },
        "overview": (
            "The Apple iPhone 16 delivers a 6.1-inch Super Retina XDR OLED display powered by the Apple A18 chip, "
            "a 48MP Fusion dual-camera system, Action Button, Camera Control, USB-C charging, 5G, and IP68 protection."
        ),
    },
    "angkor_meas:20928": {
        "specs": {
            "Screen Size": "6.7\"",
            "Display Tech": "Super Retina XDR OLED",
            "Processor": "Apple A18",
            "Camera": "48MP Fusion + 12MP Ultra Wide",
            "Network": "5G",
            "Water Resistance": "IP68",
            "Ports": "USB-C, MagSafe, Action Button & Camera Control",
            "Operating System": "iOS",
        },
        "overview": (
            "The Apple iPhone 16 Plus combines a large 6.7-inch Super Retina XDR OLED display and extended battery "
            "endurance with the Apple A18 chip, 48MP Fusion camera system, Camera Control, USB-C, and IP68 water resistance."
        ),
    },
    "angkor_meas:21847": {
        "specs": {
            "Screen Size": "6.1\"",
            "Display Tech": "Super Retina XDR OLED",
            "Processor": "Apple A18",
            "Camera": "48MP 2-in-1 Fusion Main / 12MP TrueDepth front",
            "Network": "5G (Apple C1 modem)",
            "Water Resistance": "IP68",
            "Ports": "USB-C, Action Button",
            "Operating System": "iOS",
        },
        "overview": (
            "The Apple iPhone 16e brings the A18 chip, Apple Intelligence support, a 6.1-inch Super Retina XDR OLED "
            "display, a 48MP 2-in-1 Fusion camera, USB-C, 5G connectivity, and long battery life at an accessible tier."
        ),
    },
    "angkor_meas:18799": {
        "specs": {
            "Screen Size": "7.6\" Main Foldable + 6.3\" Cover",
            "Display Tech": "Dynamic AMOLED 2X (120Hz)",
            "Processor": "Snapdragon 8 Gen 3 for Galaxy",
            "RAM": "12GB",
            "Camera": "50MP OIS + 12MP Ultrawide + 10MP 3x Telephoto",
            "Battery": "4400mAh",
            "Network": "5G",
            "Water Resistance": "IP48",
            "Operating System": "Android (One UI)",
        },
        "overview": (
            "The Samsung Galaxy Z Fold 6 is a book-style foldable smartphone featuring a 7.6-inch 120Hz Dynamic AMOLED "
            "2X main display and 6.3-inch cover screen powered by Snapdragon 8 Gen 3 for Galaxy with 12GB RAM, "
            "Galaxy AI multitasking, a 50MP triple camera, and IP48 protection."
        ),
    },
    "angkor_meas:18801": {
        "specs": {
            "Screen Size": "6.7\" Main Foldable + 3.4\" FlexWindow Cover",
            "Display Tech": "Dynamic AMOLED 2X (120Hz)",
            "Processor": "Snapdragon 8 Gen 3 for Galaxy",
            "RAM": "12GB",
            "Camera": "50MP OIS + 12MP Ultrawide",
            "Battery": "4000mAh",
            "Network": "5G",
            "Water Resistance": "IP48",
            "Operating System": "Android (One UI)",
        },
        "overview": (
            "The Samsung Galaxy Z Flip 6 is a pocketable clamshell foldable smartphone with a 6.7-inch 120Hz Dynamic "
            "AMOLED 2X screen, 3.4-inch FlexWindow cover display, Snapdragon 8 Gen 3 for Galaxy, 12GB RAM, upgraded "
            "50MP main camera, 4,000mAh battery, and IP48 rating."
        ),
    },
    "angkor_meas:21399": {
        "specs": {
            "Screen Size": "6.9\"",
            "Display Tech": "Dynamic AMOLED 2X QHD+ (120Hz)",
            "Processor": "Snapdragon 8 Elite for Galaxy",
            "RAM": "12GB",
            "Camera": "200MP Main + 50MP Ultrawide + 50MP 5x + 10MP 3x Telephoto",
            "Battery": "5000mAh",
            "Fast Charging": "45W wired / 15W wireless",
            "Network": "5G",
            "Water Resistance": "IP68",
            "Stylus Support": "Built-in S Pen",
            "Operating System": "Android (One UI)",
        },
        "overview": (
            "The Samsung Galaxy S25 Ultra is a titanium flagship smartphone featuring a 6.9-inch QHD+ 120Hz Dynamic "
            "AMOLED 2X display, Snapdragon 8 Elite for Galaxy, built-in S Pen, a quad camera headlined by a 200MP "
            "main sensor and 50MP ultrawide, 5,000mAh battery with 45W charging, and IP68 water resistance."
        ),
    },
    "angkor_meas:21888": {
        "specs": {
            "Screen Size": "6.8\"",
            "Display Tech": "TFT LCD FHD+ (120Hz)",
            "Processor": "MediaTek Dimensity 7025-Ultra",
            "Camera": "108MP main + 5MP ultrawide / 16MP front",
            "Battery": "5800mAh",
            "Fast Charging": "35W",
            "Network": "5G",
            "Operating System": "Android (MagicOS)",
        },
        "overview": (
            "The Honor X9c Smart 5G combines drop-resistant durability with a 6.8-inch 120Hz display, Dimensity "
            "7025-Ultra 5G processor, 108MP main camera, and a large 5,800mAh battery with 35W fast charging."
        ),
    },
    "angkor_meas:19697": {
        "specs": {
            "Screen Size": "6.67\"",
            "Display Tech": "LCD HD+ (90Hz)",
            "Processor": "Snapdragon 6s 4G Gen 1",
            "RAM": "6GB (+6GB extended RAM)",
            "Storage": "128GB",
            "Camera": "50MP main",
            "Battery": "5100mAh",
            "Fast Charging": "45W SUPERVOOC",
            "Operating System": "Android (ColorOS)",
        },
        "overview": (
            "The Oppo A3 features military-grade shock resistance, a 6.67-inch 90Hz display, 6GB RAM, 128GB storage, "
            "a 50MP camera, and a 5,100mAh battery paired with 45W SUPERVOOC fast charging."
        ),
    },
    # ---- Chargers ----
    "angkor_meas:14494": {
        "specs": {
            "Output Power": "140W",
            "Ports": "USB-C",
            "Charging Protocol": "USB Power Delivery 3.1 (USB-PD)",
            "Compatibility": "MacBook Pro 16-inch, MacBook Air, iPad Pro, iPhone, USB-C devices",
        },
        "overview": (
            "The Apple 140W USB-C Power Adapter delivers high-wattage USB-PD 3.1 fast charging capable of rapidly "
            "charging a 16-inch MacBook Pro as well as MacBook Air, iPad Pro, and iPhone models."
        ),
    },
    "angkor_meas:26748": {
        "specs": {
            "Output Power": "45W",
            "Ports": "USB-C",
            "Charging Protocol": "Super Fast Charging 2.0 (USB-PD 3.0 / PPS)",
            "Compatibility": "Samsung Galaxy S/Z/Tab series & USB-C devices",
        },
        "overview": (
            "The Samsung 45W Super Fast Charger uses USB-PD 3.0 with PPS to deliver Super Fast Charging 2.0 to "
            "compatible Galaxy smartphones, tablets, and USB-C laptops."
        ),
    },
    "angkor_meas:16013": {
        "specs": {
            "Output Power": "67W",
            "Ports": "USB-A / USB-C",
            "Charging Protocol": "Xiaomi 67W Turbo Charging / USB-PD",
            "Compatibility": "Xiaomi, Redmi, Poco smartphones & USB-C devices",
        },
        "overview": (
            "The Xiaomi 67W Super Fast Charger delivers rapid 67W turbo charging for compatible Xiaomi, Redmi, and "
            "Poco smartphones as well as standard USB-C electronics."
        ),
    },
    "angkor_meas:20046": {
        "specs": {
            "Output Power": "67W",
            "Ports": "USB-A / USB-C",
            "Charging Protocol": "Xiaomi 67W Turbo Charging / USB-PD",
            "Compatibility": "Xiaomi, Redmi, Poco smartphones & USB-C devices",
        },
        "overview": (
            "The Xiaomi 67W Super Fast Charger provides high-speed 67W charging for supported Xiaomi, Redmi, and "
            "Poco phones along with general USB-C devices."
        ),
    },
    "angkor_meas:20049": {
        "specs": {
            "Output Power": "120W",
            "Ports": "USB-A / USB-C",
            "Charging Protocol": "Xiaomi 120W HyperCharge / USB-PD",
            "Compatibility": "Xiaomi flagship phones, laptops & USB-C devices",
        },
        "overview": (
            "The Xiaomi 120W HyperCharge Super Fast Charger delivers up to 120W output for ultra-rapid charging of "
            "supported Xiaomi flagship phones and USB-C devices with multi-layer thermal protection."
        ),
    },
    "angkor_meas:24122": {
        "specs": {
            "Output Power": "33W",
            "Ports": "USB-A / USB-C",
            "Charging Protocol": "Xiaomi 33W Fast Charging / USB-PD",
            "Compatibility": "Xiaomi, Redmi smartphones & USB-C devices",
        },
        "overview": (
            "The Xiaomi 33W Fast Charger offers compact 33W fast charging suitable for Redmi and Xiaomi phones as "
            "well as everyday USB-C accessories."
        ),
    },
    "angkor_meas:27410": {
        "specs": {
            "Output Power": "80W",
            "Ports": "USB-A + included fast-charge cable",
            "Charging Protocol": "OPPO 80W SUPERVOOC",
            "Compatibility": "OPPO, OnePlus, Realme SUPERVOOC smartphones",
        },
        "overview": (
            "The OPPO 80W SUPERVOOC Power Adapter includes a matching high-current charging cable to deliver rapid "
            "80W SUPERVOOC charging for supported OPPO, OnePlus, and Realme smartphones."
        ),
    },
    "angkor_meas:15007": {
        "specs": {
            "Output Power": "15W",
            "Charging Type": "Qi Wireless Charging Pad",
            "Ports": "USB-C input",
            "Compatibility": "Qi-enabled smartphones and wireless earbud cases",
        },
        "overview": (
            "The Huawei 15W Wireless Charger is a slim Qi-compatible charging pad with USB-C input delivering up to "
            "15W wireless charging for supported smartphones and wireless earbuds."
        ),
    },
}


def export_enrichment(output_path: Path | None = None) -> Path:
    target = output_path or (config.PROCESSED_DATA_DIR / "catalog_enrichment.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(CURATED_CATALOG_ENRICHMENT, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


if __name__ == "__main__":
    out = export_enrichment()
    print(f"Wrote {len(CURATED_CATALOG_ENRICHMENT)} curated catalog enrichments -> {out}")
