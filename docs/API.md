# CatalogSearch ML Backend API Contract

This repository runs as a standalone **FastAPI ML Backend** so your frontend can live in a separate repository (Next.js, React/Vite, Vue, etc.).

## Base URL & Interactive Docs

- Local dev server: `http://127.0.0.1:8000`
- Versioned API prefix: `http://127.0.0.1:8000/api/v1`
- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI JSON (for automatic TypeScript client/type generation): `http://127.0.0.1:8000/openapi.json`

Configure allowed frontend origins in `.env`:

```env
CORS_ORIGINS=http://localhost:3000,http://localhost:5173
```

---

## Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Service readiness, version, model status, catalog size |
| `POST` | `/api/v1/query` | **Primary endpoint**: classifies intent (`search` vs `info`) and routes to IR or RAG |
| `POST` | `/api/v1/classify` | Standalone ML intent prediction (`label`, `confidence`, `low_confidence`) |
| `POST` | `/api/v1/search` | Direct product search (`tfidf` \| `bm25` \| `dense` \| `hybrid`) with optional `category` & `max_price` |
| `POST` | `/api/v1/chat` | Direct RAG chatbot endpoint with optional `history` (follow-ups are rewritten using prior user turns) |
| `POST` | `/api/v1/chat/stream` | Same as `/chat` but streams the answer as Server-Sent Events (see [Chat streaming](#chat-streaming-sse)) |
| `GET` | `/api/v1/products` | Paginated catalog browse (`category`, `brand`, `min_price`, `max_price`, `sort`, `page`, `page_size`) |
| `GET` | `/api/v1/products/{product_id}` | Single product detail (supports colons in IDs, e.g. `angkor_meas:15619`) |
| `GET` | `/api/v1/categories` | Category list with counts and min/max prices for sidebar filters |
| `GET` | `/api/v1/model/info` | Active versioned classifier artifact metadata and search index stats |
| `GET` | `/api/v1/analytics` | Query log metrics, drift status, and low-confidence queries to relabel |
| `POST` | `/api/v1/feedback` | Save a verified `(query, label)` correction to `data/labeled/intent_queries.csv` |

*(Root aliases `/health`, `/query`, `/search`, `/chat`, `/analytics` also remain active for backwards compatibility.)*

---

## TypeScript Types (copy into your frontend repo)

```ts
export type IntentLabel = "search" | "info";
export type RetrievalMethod = "tfidf" | "bm25" | "dense" | "hybrid";

export interface ProductItem {
  product_id: string;
  title: string;
  brand: string;
  category: string;
  price: number | null;
  rating: number | null;
  source: string;
  description: string;
  specs: Record<string, string>;
  features?: string[];
  image_url: string;
  source_url: string;
  score?: number | null;
  retrieval_method?: RetrievalMethod | null;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface GroundingDetail {
  grounded: boolean;
  cited_product_ids: string[];      // retrieved products the answer actually references
  unsupported_prices: number[];     // $ amounts that match no retrieved product price
  unsupported_products: string[];   // product names / model codes / ids not in the retrieved set
  reason: "ok" | "empty_answer" | "no_products" | "no_product_cited"
        | "unsupported_price" | "unsupported_product";
}

export interface ChatResult {
  answer: string;
  retrieved_products: ProductItem[];
  grounded: boolean;                // === grounding.grounded
  grounding: GroundingDetail;
  used_fallback: boolean;           // true when the answer is the extractive catalog summary, not an LLM
  provider: "openai" | "ollama" | "fallback";   // client that produced the answer
}

export interface QueryResponse {
  intent: IntentLabel;
  confidence: number;
  low_confidence: boolean;
  route: "retrieval" | "rag";
  latency_ms: number;
  result: ProductItem[] | ChatResult;
}
```

---

## Frontend `fetch` Example

```ts
const API_BASE = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000/api/v1";

export async function sendQuery(
  query: string,
  options?: {
    sessionId?: string;
    method?: RetrievalMethod;
    topK?: number;
    category?: string;
    maxPrice?: number;
    history?: ChatTurn[];
  }
): Promise<QueryResponse> {
  const res = await fetch(`${API_BASE}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      session_id: options?.sessionId ?? "web-client",
      method: options?.method ?? "hybrid",
      top_k: options?.topK ?? 10,
      category: options?.category,
      max_price: options?.maxPrice,
      history: options?.history,
    }),
  });
  if (!res.ok) throw new Error(`API error ${res.status}: ${await res.text()}`);
  return res.json();
}
```

Check `response.route === "retrieval"` to render the product grid (`response.result as ProductItem[]`), or `response.route === "rag"` to render the conversational answer card with cited products (`response.result as ChatResult`).

You can also auto-generate all frontend types directly from the live OpenAPI spec:

```bash
npx openapi-typescript http://127.0.0.1:8000/openapi.json -o src/types/catalogsearch-api.ts
```

---

## Chat grounding & multi-turn behaviour

- **Context sent to the LLM** includes, per retrieved product: title, id, brand, category, price, rating,
  the most relevant `specs` (RAM, CPU, storage, screen, battery, ...), `features`, and a ~500 character
  description. Missing data is passed as `not listed in catalog`, and the model is told to say so
  instead of guessing.
- **Follow-ups** such as `"what about under $800?"` are rewritten with the earlier *user* turns before
  retrieval (`["best laptop for programming"]` -> `"laptop for programming under $800"`). Send the
  full `history` on every call; a message that names its own device type is treated as a new topic.
- **Grounding** (`grounded`, `grounding`) is `true` only when the answer references at least one retrieved
  product **and** every product id, `[n]` reference, brand + model mention, model code and `$` amount
  in it is supported by the retrieved products (or by the price the user typed in the query).
  Prices are compared against the product cited in the same sentence, with a tolerance of
  max($1, 1%). Show an "unverified" badge when `grounded` is `false`; `grounding.reason` says why.
- **Fallback visibility**: `used_fallback` / `provider` tell the UI whether an LLM wrote the answer.
  When the configured LLM is unreachable or empty, the backend answers with the extractive catalog
  summary and sets `used_fallback: true, provider: "fallback"`.

## Chat streaming (SSE)

`POST /api/v1/chat/stream` takes the same body as `/chat` (`{ query, history?, top_k? }`) and responds with
`Content-Type: text/event-stream`. Because it is a `POST`, use `fetch` + a stream reader (the browser
`EventSource` API only supports `GET`). Events arrive in this order:

| Event | `data` payload | Client action |
|---|---|---|
| `products` | `{ retrieved_products: ProductItem[] }` | Render the product cards immediately |
| `token` | `{ text: string }` (repeated) | Append `text` to the answer bubble |
| `fallback` | `{ reason: "llm_error", failed_provider: string }` *(only if the LLM fails)* | **Clear** the answer text received so far; the extractive answer follows as new `token` events |
| `done` | `{ answer, grounded, grounding, used_fallback, provider }` | Replace the bubble with `answer`, show the grounded badge |

```ts
export async function streamChat(
  query: string,
  history: ChatTurn[],
  on: {
    products?: (p: ProductItem[]) => void;
    token?: (text: string) => void;
    reset?: () => void;
    done?: (r: Omit<ChatResult, "retrieved_products">) => void;
  }
) {
  const res = await fetch(`${API_BASE}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, history }),
  });
  if (!res.ok || !res.body) throw new Error(`API error ${res.status}`);

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let end: number;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const event = /^event: (.+)$/m.exec(frame)?.[1];
      const data = JSON.parse(/^data: (.+)$/m.exec(frame)?.[1] ?? "{}");
      if (event === "products") on.products?.(data.retrieved_products);
      else if (event === "token") on.token?.(data.text);
      else if (event === "fallback") on.reset?.();
      else if (event === "done") on.done?.(data);
    }
  }
}
```

Backend note: `generate_answer_stream()` in `deployment/rag.py` yields `{"event", "data"}` dicts and
`format_sse()` turns each into a frame, so the route is a thin
`StreamingResponse(..., media_type="text/event-stream")` wrapper (`api.py`, owned by the backend lead).
Call `close_http_client()` from the app shutdown hook to release the shared LLM connection pool.
