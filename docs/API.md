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
| `POST` | `/api/v1/auth/signup` | Register a new user account and receive `access_token` + `refresh_token` |
| `POST` | `/api/v1/auth/login` | Sign in with email + password and receive `access_token` + `refresh_token` |
| `POST` | `/api/v1/auth/refresh` | Rotate a refresh token for a fresh `access_token` + `refresh_token` |
| `POST` | `/api/v1/auth/logout` | Revoke the provided `refresh_token` (or all sessions with `all_sessions: true`) |
| `GET` | `/api/v1/auth/me` | Return the currently authenticated user profile *(Bearer JWT required)* |
| `GET` | `/api/v1/conversations` | List the authenticated user's chat assistant conversations *(newest first)* |
| `POST` | `/api/v1/conversations` | Start a new empty chat assistant conversation |
| `GET` | `/api/v1/conversations/{conversation_id}` | Load a saved conversation and its ordered message history |
| `PATCH` | `/api/v1/conversations/{conversation_id}` | Rename a saved conversation |
| `DELETE` | `/api/v1/conversations/{conversation_id}` | Delete a saved conversation and its messages |
| `GET` | `/api/v1/history/searches` | List the authenticated user's previous searches *(newest first)* |
| `GET` | `/api/v1/history/searches/latest` | Fetch the user's **last previous search** for quick resume |
| `DELETE` | `/api/v1/history/searches/{search_id}` | Delete a single search history item |
| `DELETE` | `/api/v1/history/searches` | Clear all search history for the current user |
| `GET` | `/api/v1/health` | Service readiness, version, model status, catalog size |
| `POST` | `/api/v1/query` | **Primary endpoint**: classifies intent (`search` vs `info`) and routes to IR or RAG *(records search/chat history if authenticated)* |
| `POST` | `/api/v1/classify` | Standalone ML intent prediction (`label`, `confidence`, `low_confidence`) |
| `POST` | `/api/v1/search` | Direct product search (`tfidf` \| `bm25` \| `dense` \| `hybrid`) with optional `category` & `max_price` *(records search history if authenticated)* |
| `POST` | `/api/v1/chat` | Direct RAG chatbot endpoint with optional `history` (follow-ups are rewritten using prior user turns) & `conversation_id` |
| `POST` | `/api/v1/chat/stream` | Same as `/chat` but streams the answer as Server-Sent Events (`text/event-stream`, see [Chat streaming](#chat-streaming-sse)) with optional `conversation_id` |
| `GET` | `/api/v1/products` | Paginated catalog browse (`category`, `brand`, `min_price`, `max_price`, `sort`, `page`, `page_size`) |
| `GET` | `/api/v1/products/{product_id}` | Single product detail (supports colons in IDs, e.g. `angkor_meas:15619`) |
| `GET` | `/api/v1/categories` | Category list with counts and min/max prices for sidebar filters |
| `GET` | `/api/v1/model/info` | Active versioned classifier artifact metadata and search index stats |
| `GET` | `/api/v1/analytics` | Query log metrics, drift status, and low-confidence queries *(admin JWT or `X-API-Key`)* |
| `POST` | `/api/v1/feedback` | Persist a verified `(query, label)` correction to Postgres `feedback_labels` or local CSV *(admin JWT or `X-API-Key`)* |

*(Root aliases `/health`, `/query`, `/search`, `/chat`, `/chat/stream`, `/analytics` also remain active for backwards compatibility.)*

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
  conversation_id?: string | null;
}

export interface QueryResponse {
  intent: IntentLabel;
  confidence: number;
  low_confidence: boolean;
  route: "retrieval" | "rag";
  latency_ms: number;
  result: ProductItem[] | ChatResult;
  conversation_id?: string | null;
}

export interface UserPublic {
  id: string;
  email: string;
  display_name: string;
  role: "user" | "admin";
  created_at: string;
}

export interface AuthResponse {
  user: UserPublic;
  access_token: string;
  refresh_token: string;
  token_type: "bearer";
  expires_in: number;
}

export interface ConversationSummary {
  id: string;
  title: string;
  message_count: number;
  last_message_preview: string;
  created_at: string;
  updated_at: string;
}

export interface ChatMessageItem {
  id: number;
  role: "user" | "assistant";
  content: string;
  retrieved_products: ProductItem[];
  grounded: boolean | null;
  created_at: string;
}

export interface ConversationDetail {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: ChatMessageItem[];
}

export interface SearchHistoryItem {
  id: number;
  query: string;
  intent: string | null;
  route: string | null;
  method: RetrievalMethod | null;
  category: string | null;
  max_price: number | null;
  result_count: number;
  conversation_id: string | null;
  created_at: string;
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
| `sources` | `{ retrieved_products: ProductItem[], conversation_id? }` | Render candidate product cards (empty for conversational messages) |
| `token` | `{ token: string }` (repeated) | Append `token` to the answer bubble |
| `fallback` | `{ reason: "llm_error", failed_provider: string }` *(only if the LLM fails)* | **Clear** the answer text received so far; the extractive answer follows as new `token` events |
| `done` | `{ answer, grounded, grounding, retrieved_products, used_fallback, provider, conversation_id? }` | Replace the bubble with `answer`, sync product cards with `retrieved_products`, show the grounded badge |

```ts
export async function streamChat(
  query: string,
  history: ChatTurn[],
  on: {
    sources?: (p: ProductItem[]) => void;
    token?: (text: string) => void;
    reset?: () => void;
    done?: (r: ChatResult) => void;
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
      if (event === "sources") on.sources?.(data.retrieved_products);
      else if (event === "token") on.token?.(data.token);
      else if (event === "fallback") on.reset?.();
      else if (event === "done") on.done?.(data);
    }
  }
}
```

Backend note: `generate_answer_stream()` in `deployment/rag.py` yields `{"event", "data"}` dicts and
`api.py` (`_stream_chat_events`) serializes each one as an SSE frame, adding `conversation_id` to `sources`
and `done` for signed-in users. Call `close_http_client()` from the app shutdown hook to release the shared
LLM connection pool.
