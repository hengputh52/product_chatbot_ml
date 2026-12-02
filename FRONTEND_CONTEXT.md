# CatalogSearch Web — Frontend Context & Build Prompt

You are building the standalone frontend web application (`catalogsearch-web`) for **CatalogSearch**, an ML-powered electronics e-commerce search & advisory platform backed by an existing FastAPI ML backend (`catalogsearch-ml`) running at `NEXT_PUBLIC_API_URL` / `VITE_API_URL` (default `http://127.0.0.1:8000/api/v1`).

Do NOT build backend ML/IR logic in the frontend — consume the REST API endpoints documented below.

---

## 1. Design Direction & Visual Identity

**Theme:** Minimalist, clean electronic hardware aesthetic fused with a grounded, futuristic ***Rogue One: A Star Wars Story*** visual language (Scarif Imperial Data Vault, tactical briefing terminals, utilitarian Rebel hardware — paired with Braun / Nothing / Teenage Engineering industrial minimalism).

### Visual Principles
- **Clean utilitarian futurism** — generous negative space, strict Swiss grid alignment, sharp geometry (`2px–4px` micro-radius or subtle chamfered corners), crisp `1px` hairline borders, zero generic purple gradients or cartoonish neon glow.
- **Tactical hardware telemetry** — display real ML metadata cleanly as subtle technical readouts: intent badge (`SEARCH` / `INFO`), confidence score (`CONF 96.4%`), routing path (`ROUTE // HYBRID IR` or `ROUTE // RAG`), and response latency (`14.2ms`).
- **Color Palette (Dark Tactical Default)**
  - Canvas background: `#0A0D10` (Deep Obsidian)
  - Primary surface / cards: `#11161C` (Brushed Durasteel)
  - Elevated surface / inputs: `#171E26`
  - Hairline borders: `#242F3B` (active/hover border: `#3B4D61`)
  - Primary text: `#E6EDF3` (Imperial Titanium White)
  - Secondary / metadata text: `#8494A5` (Muted Steel)
  - Primary accent (Search / Price / Action): `#E5A00D` (Tactical Amber)
  - Secondary accent (Info / RAG / Data Link): `#38BDF8` (Scarif Telemetry Cyan)
  - Verified / Grounded status: `#2DD4BF` (Signal Emerald)
  - Low-confidence / Warning: `#F97316`
- **Typography**
  - UI & Headings: `Space Grotesk` (or `Inter`) — crisp, geometric, high legibility
  - Technical data, specs, product IDs, prices, ML telemetry: `JetBrains Mono` (or `IBM Plex Mono`)
- **Micro-details**
  - Subtle architectural dot-grid or faint hairline frame in the hero command bar
  - Monospace uppercase micro-labels (`CAT // HEADPHONES`, `SPEC.SHEET`, `GROUNDED: VERIFIED`)
  - Smooth, restrained transitions (`150ms–200ms` ease-out); subtle skeleton shimmer while querying

---

## 2. Recommended Tech Stack

- **Framework:** Next.js 15+ (App Router) + TypeScript *(or React 19 + Vite + React Router + TypeScript)*
- **Styling:** Tailwind CSS v4 + CSS design tokens
- **Icons:** `lucide-react` (thin 1.5px stroke for clean electronic aesthetic)
- **Data Fetching:** Native `fetch` typed client (or TanStack Query)
- **Optional Type Generation:** `npx openapi-typescript http://127.0.0.1:8000/openapi.json -o src/types/api.ts`

---

## 3. Core Features & User Flows

### A. Unified Smart Command Search (Home + Header Bar)
- Central command-style search bar supporting both product lookups (`"sony wh-1000xm5"`, `"65w usb-c gan charger"`) and natural questions (`"which laptop is best for programming?"`).
- Submitting calls `POST /api/v1/query`:
  - Displays an **ML Routing Telemetry Strip** above results: predicted intent (`SEARCH` or `INFO`), confidence percentage, route (`HYBRID IR` vs `RAG`), latency in `ms`, and a subtle **"Wrong route? Switch & report"** action calling `POST /api/v1/feedback` so users can correct misclassifications.
  - If `route === "retrieval"`: renders the ranked **Product Grid** with relevance score indicator and a retrieval method toggle (`hybrid` | `bm25` | `tfidf` | `dense`) that re-queries `POST /api/v1/search`.
  - If `route === "rag"`: renders the **Grounded AI Advisory Response Panel** inline (with a button to continue the conversation in the full Chatbot view) alongside the cited `retrieved_products` cards.
- Optional live intent preview badge as the user types (debounced `POST /api/v1/classify`).

### B. Product Listing / Catalog Browse (`/products`)
- Powered by `GET /api/v1/products` and `GET /api/v1/categories`.
- **Left Tactical Filter Rail** (collapsible drawer on mobile):
  - Canonical category selector with live counts (`phone`, `laptop`, `pc`, `headphones`, `charger`, `power_bank`, etc.) from `GET /api/v1/categories`
  - Price range filter (`min_price`, `max_price`) and brand filter
  - Sort control (`default`, `price_asc`, `price_desc`, `rating_desc`)
- **Minimalist Hardware Product Cards**:
  - Clean image frame with subtle dark matte container & fallback icon if image fails
  - Brand + monospace category tag, concise 2-line title, price in amber monospace, rating badge, quick view / detail link
- **Pagination bar** (`page`, `page_size`, `total_pages`, total count readout).

### C. Product Detail Page (`/products/[productId]`)
- Powered by `GET /api/v1/products/{product_id}` (URL-encode `product_id` since IDs contain colons like `angkor_meas:15619`).
- Split industrial layout:
  - Left: framed product visual + source link badge (`source_url`) + product ID telemetry
  - Right: title, brand, category chip, price, rating, description, and primary CTA **"Ask Advisor About This Device"** (opens the RAG chatbot pre-filled with a question referencing this product)
- **Technical Specifications Grid**: renders `specs` key-value pairs in a crisp 2-column monospace spec sheet table.
- **Similar Devices Strip**: calls `POST /api/v1/search` with the product's title (`method: "hybrid"`, `top_k: 5`, excluding current ID) to show related electronics.

### D. AI Electronics Advisor Chatbot (`/chat` + Global Slide-Over Drawer)
- Powered by `POST /api/v1/chat` with multi-turn `history: [{ role, content }]`.
- Clean tactical terminal chat interface:
  - Starter prompt chips (e.g., *"Best laptop under $1000 for coding?"*, *"Can a 65W GaN charger power a MacBook?"*, *"Compare Sony WH-1000XM5 vs Bose QuietComfort"*)
  - Assistant messages show a **`GROUNDED: VERIFIED`** (emerald) or **`UNVERIFIED`** indicator from `response.grounded`
  - Every assistant answer displays compact clickable **Cited Product Cards** (`retrieved_products`) linking directly to `/products/[productId]`
  - Clear session / new thread button.

### E. Optional System Telemetry Drawer / Status Page (`/status`)
- Powered by `GET /api/v1/health`, `GET /api/v1/model/info`, and `GET /api/v1/analytics`.
- Displays active ML model artifact, indexed product count, intent distribution (`search` vs `info`), mean confidence, latency (`p50`/`p95`), and drift status (`HEALTHY` / `DRIFT DETECTED`).

---

## 4. Suggested Frontend Folder Structure

```text
catalogsearch-web/
├── .env.local.example              # NEXT_PUBLIC_API_URL=http://127.0.0.1:8000/api/v1
├── package.json
├── tailwind.config.ts
├── tsconfig.json
└── src/
    ├── app/                        # (or src/pages/ if using Vite)
    │   ├── layout.tsx              # Top HUD navbar, fonts (Space Grotesk + JetBrains Mono), Chat Drawer provider
    │   ├── page.tsx                # Hero Unified Smart Search + featured categories + instant results
    │   ├── products/
    │   │   ├── page.tsx            # Catalog Listing with sidebar filters, sort & pagination
    │   │   └── [id]/
    │   │       └── page.tsx        # Product Detail + Spec Sheet + Similar Products
    │   ├── chat/
    │   │   └── page.tsx            # Full-screen RAG Electronics Advisor Chatbot
    │   └── status/
    │       └── page.tsx            # Optional ML Model & Drift Telemetry view
    ├── components/
    │   ├── layout/
    │   │   ├── Navbar.tsx          # Minimal top bar: Brand, Search trigger, Catalog, Advisor, System status dot
    │   │   └── Footer.tsx
    │   ├── search/
    │   │   ├── CommandSearchBar.tsx    # Unified search input + live intent badge + method selector
    │   │   ├── IntentTelemetryBar.tsx  # Displays intent, confidence, route, latency + feedback button
    │   │   └── InlineRagPanel.tsx      # Inline answer card when /query routes to RAG
    │   ├── catalog/
    │   │   ├── FilterSidebar.tsx       # Category facets, price range, brand, sort
    │   │   ├── ProductCard.tsx         # Minimalist hardware card
    │   │   ├── ProductGrid.tsx         # Responsive grid + skeletons + empty state
    │   │   └── Pagination.tsx
    │   ├── product/
    │   │   ├── ProductHero.tsx         # Image, title, price, rating, "Ask Advisor" CTA
    │   │   ├── SpecTable.tsx           # Monospace key-value technical specifications table
    │   │   └── RelatedProducts.tsx
    │   ├── chat/
    │   │   ├── ChatWindow.tsx          # Message list, starter prompts, input bar
    │   │   ├── ChatDrawer.tsx          # Slide-over chatbot accessible from any page
    │   │   ├── MessageBubble.tsx       # Grounded badge + markdown answer
    │   │   └── CitedProductStrip.tsx   # Compact clickable product references
    │   └── ui/
    │       ├── Badge.tsx               # Tactical amber/cyan/emerald badges
    │       ├── Button.tsx              # Crisp precision buttons
    │       ├── Panel.tsx               # 1px bordered durasteel container with optional corner ticks
    │       └── Skeleton.tsx
    ├── lib/
    │   ├── api.ts                  # Typed fetch wrappers for all /api/v1 endpoints
    │   └── format.ts               # Price, confidence %, latency, and ID encoding helpers
    └── types/
        └── api.ts                  # TypeScript interfaces matching FastAPI /openapi.json
```

---

## 5. Backend API Endpoints Reference (`http://127.0.0.1:8000/api/v1`)

| Method | Path | Usage |
|---|---|---|
| `GET` | `/health` | Navbar live status indicator (`status`, `catalog_size`, `model_loaded`) |
| `POST` | `/query` | Unified ML-routed query (`{ query, session_id, method, top_k, category, max_price, history }`) |
| `POST` | `/classify` | Live intent preview (`{ query }` -> `{ label, confidence, low_confidence }`) |
| `POST` | `/search` | Direct IR search (`{ query, method, top_k, category, max_price }`) |
| `POST` | `/chat` | Direct RAG advisor (`{ query, history, top_k }` -> `{ answer, retrieved_products, grounded }`) |
| `GET` | `/products` | Paginated listing (`?category=&brand=&min_price=&max_price=&sort=&page=1&page_size=20`) |
| `GET` | `/products/{product_id}` | Single product detail (always `encodeURIComponent(productId)`) |
| `GET` | `/categories` | Sidebar filter facets (`category`, `count`, `is_target`, `min_price`, `max_price`) |
| `GET` | `/model/info` | Active classifier metadata + index dimensions |
| `GET` | `/analytics` | Query volume, confidence, latency, drift report |
| `POST` | `/feedback` | User intent correction (`{ query, label }`) |

---

## 6. Build Requirements

1. Fully responsive (desktop tactical 12-column grid, clean mobile drawers).
2. Graceful error states if the ML backend is offline (clear banner with retry button).
3. Safe image handling (fallback placeholder for missing/broken external `image_url`).
4. Keep the UI crisp, calm, and scannable — futuristic precision inspired by *Rogue One* interfaces without sacrificing everyday e-commerce usability.
