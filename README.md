# NovaCart Customer Support and Escalation System

[![CI](https://github.com/MCharan03/customer-support-agentic-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/MCharan03/customer-support-agentic-ai/actions/workflows/ci.yml)

A locally runnable, multi-agent customer-support system for the fictional company **NovaCart**. It answers product and billing questions from NovaCart manuals, FAQs, and policies, routes work between independent agents over HTTP/JSON **A2A**, reviews every answer against company policy, corrects unsupported promises, pauses for **supervisor approval** in n8n, and keeps a complete ticket lifecycle in SQLite.

No paid APIs are used. The LLM is a local Ollama model; embeddings run locally through ChromaDB.

## Screenshots

| Console | A ticket under review |
|---|---|
| ![Console](docs/screenshots/console-idle.jpg) | ![Ticket review](docs/screenshots/ticket-review.jpg) |

![Supervisor gate](docs/screenshots/supervisor-gate.jpg)

---

## 1. What the system does

- Receives a customer ticket (`POST /tickets`) and stores it with `RECEIVED` status.
- **Query Classifier Agent** classifies the query (category, intent, priority, escalation, exception, confidence).
- Routes the ticket to the **Product Specialist** or **Billing Specialist** through a real HTTP A2A call (`POST /a2a/tasks`), never a direct Python function call.
- Specialists retrieve NovaCart evidence from ChromaDB before answering and cite each chunk's source and section.
- **Policy Reviewer Agent** checks the draft for unsupported promises, fabricated guarantees, wrong refund commitments, unauthorized exceptions, missing evidence, unsafe claims, and approval claims.
- A deterministic promise guardrail catches forbidden timelines even when the model says the draft is compliant, and supplies a grounded correction.
- Every final response requires **supervisor approval**; exception requests require an **exception approval**. Only a named human decision recorded through `POST /supervisor/decision` can approve.
- n8n drives the workflow, pauses at a Wait node for the supervisor, and updates the ticket through the API.

---

## 2. Architecture

```mermaid
flowchart TD
    C[Customer] --> N8N[n8n Ticket Intake<br/>Webhook]
    N8N --> T[Create Ticket<br/>POST /tickets]
    T --> QC[Query Classifier Agent]
    QC -->|A2A HTTP POST /a2a/tasks| PS[Product Specialist]
    QC -->|A2A HTTP POST /a2a/tasks| BS[Billing Specialist]
    PS --> RAG[(ChromaDB<br/>manuals · FAQs · policies)]
    BS --> RAG
    PS --> PR[Policy Reviewer Agent]
    BS --> PR
    RAG --> PR
    PR --> CHK{Policy compliant?<br/>Exception requested?}
    CHK -->|Final response| WAIT[Supervisor Approval<br/>n8n Wait node]
    CHK -->|Exception| WAIT
    WAIT -->|APPROVE| FINAL[Final Customer Response]
    WAIT -->|REVISE| QC
    WAIT -->|REJECT| REJECT[Policy-safe rejection notice]
    FINAL --> UPD[Ticket Update<br/>RESPONDED → RESOLVED]
    REJECT --> UPD
    UPD --> N8N
    N8N --> C
```

### Agent boundaries

```mermaid
flowchart LR
    subgraph API[FastAPI service · port 8000]
        A2A[A2A Server<br/>POST /a2a/tasks]
        CLASS[Classifier]
        PROD[Product Specialist]
        BILL[Billing Specialist]
        REVIEW[Policy Reviewer]
        SVC[Ticket + Approval service]
    end
    CLASS -- HTTP A2A --> A2A
    A2A --> PROD
    A2A --> BILL
    SVC --> CLASS
    SVC --> REVIEW
    PROD --> RAG[(ChromaDB)]
    BILL --> RAG
    REVIEW --> RAG
```

The classifier imports no specialist class. It builds an `A2ATaskRequest` and sends it through `A2AClient` to `A2A_BASE_URL/a2a/tasks`. The A2A server resolves the receiver from a registry and executes that agent. The same router can be served independently with `uvicorn a2a.server:app --port 8100`; point `A2A_BASE_URL` at it if you want the specialists in a separate process.

---

## 3. Project structure

```text
customer-support-agentic-ai/
├── agents/
│   ├── classifier/           # Query Classifier agent + prompt
│   ├── product_specialist/   # Product Specialist agent + prompt
│   ├── billing_specialist/   # Billing Specialist agent + prompt
│   ├── policy_reviewer/      # Policy Reviewer agent, prompt, guardrail
│   ├── prompt_guard.py       # untrusted-text delimiters for every prompt
│   ├── routing.py            # category → specialist/task mapping
│   └── specialist_base.py    # shared retrieve → LLM → evidence flow
├── a2a/
│   ├── protocol.py           # A2ATaskRequest / A2ATaskResponse
│   ├── client.py             # HTTP client used by the classifier
│   └── server.py             # /a2a/tasks, /a2a/agents, agent registry
├── retrieval/
│   ├── document_loader.py    # Markdown/TXT/PDF loading, section chunking
│   ├── embeddings.py         # Chroma MiniLM / Ollama / offline hash
│   ├── vector_store.py       # ChromaDB persistence + metadata filters
│   ├── retriever.py          # similarity search with topic fallback
│   └── ingest.py             # knowledge rebuild CLI
├── knowledge/
│   ├── manuals/              # product + subscription manuals
│   ├── faqs/                 # product, billing, refund FAQs
│   └── policies/             # billing, refund, cancellation, escalation, exception
├── api/main.py               # FastAPI endpoints + A2A router
├── services/
│   ├── ticket_service.py     # lifecycle transitions and guardrails
│   └── approval_service.py   # supervisor decision → customer text
├── database/database.py      # SQLite tickets, events, A2A tasks
├── llm/                      # Ollama chat + structured JSON repair
├── models/schemas.py         # all Pydantic contracts
├── evaluation/
│   ├── datasets/             # labeled classifier and RAG cases
│   └── run_eval.py           # accuracy harness + JSON report
├── api/ui/index.html         # interactive browser console
├── n8n/customer_support_workflow.json
├── tests/                    # pytest suite
├── docs/screenshots/         # console screenshots used by this README
├── .github/workflows/ci.yml  # lint, type check, offline tests
├── main.py                   # serve / demo / ingest CLI
├── config.py                 # .env settings
├── pyproject.toml            # ruff + mypy configuration
├── requirements.txt
├── requirements-dev.txt      # ruff + mypy
├── .env.example
└── README.md
```

---

## 4. Agents

| Agent | Responsibility | Code |
|---|---|---|
| Query Classifier | Category, intent, priority, specialist need, escalation, exception flag, confidence. Applies deterministic overrides for exception language and requests for personal contact details. | `agents/classifier/agent.py` |
| Product Specialist | NovaCart Hub setup, LEDs, Wi-Fi, resets, features, troubleshooting. Retrieves product evidence before answering. | `agents/product_specialist/` |
| Billing Specialist | Duplicate charges, invoices, renewal charges, payment retries, refunds, cancellations, billing disputes. | `agents/billing_specialist/` |
| Policy Reviewer | Reviews draft against company policy passages and specialist evidence; flags violations; supplies a corrected customer-facing draft. | `agents/policy_reviewer/` |
| Supervisor (human) | The only authority that can approve a final response or an exception. Acts through n8n's Wait node → `POST /supervisor/decision`. | `services/approval_service.py` |

### Classifier output

```json
{
  "ticket_id": "TKT-1001",
  "category": "BILLING",
  "intent": "duplicate_charge",
  "priority": "HIGH",
  "requires_specialist": true,
  "requires_escalation": false,
  "exception_requested": false,
  "confidence": 0.95,
  "specialist": "billing-specialist",
  "task": "analyze_billing_query"
}
```

Categories: `PRODUCT`, `BILLING`, `REFUND`, `CANCELLATION`, `TECHNICAL`, `COMPLAINT`, `POLICY_EXCEPTION`, `UNKNOWN`.

Unknown queries and personal-contact requests are escalated and skip specialist routing. They still pass through policy review and supervisor approval.

---

## 5. A2A protocol

Endpoints (mounted by the API and available in the standalone A2A app):

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/a2a/tasks` | Submit a task to a named agent |
| `GET` | `/a2a/tasks/{task_id}` | Read the stored task, result, evidence, status |
| `GET` | `/a2a/agents` | Agent capability discovery |

Request:

```json
{
  "task_id": "TASK-4B1D9BA2343C",
  "sender": "query-classifier",
  "receiver": "billing-specialist",
  "task": "analyze_billing_query",
  "ticket_id": "TKT-1001",
  "payload": {
    "intent": "duplicate_charge",
    "query": "I was charged twice",
    "category": "BILLING",
    "priority": "HIGH"
  },
  "timestamp": "2026-11-23T12:31:08+00:00"
}
```

Response (stored in `a2a_tasks` and returned over HTTP):

```json
{
  "task_id": "TASK-4B1D9BA2343C",
  "sender": "query-classifier",
  "receiver": "billing-specialist",
  "task": "analyze_billing_query",
  "ticket_id": "TKT-1001",
  "status": "COMPLETED",
  "result": {
    "answer": "NovaCart investigates ...",
    "evidence": [],
    "confidence": 0.9,
    "requires_escalation": false,
    "insufficient_evidence": false
  },
  "evidence": [
    {
      "source": "billing_policy.md",
      "section": "3.2",
      "text": "NovaCart investigates reported duplicate charges within 2 business days ...",
      "score": 0.81
    }
  ],
  "error": null,
  "timestamp": "2026-11-23T12:31:08+00:00",
  "completed_at": "2026-11-23T12:31:12+00:00"
}
```

- Unknown receiver → HTTP `404` with error code `unknown_agent`.
- Specialist failure (for example Ollama down) → task stored as `FAILED`, response status `FAILED` with an explicit error, and the ticket is moved to `ESCALATED`; the workflow does not pretend success.
- A2A client timeout/unreachable → `ServiceError` (`a2a_timeout` / `a2a_unavailable`) surfaced through the API.

Try it directly:

```bash
curl -X POST http://127.0.0.1:8000/a2a/tasks ^
  -H "Content-Type: application/json" ^
  -d "{\"sender\":\"query-classifier\",\"receiver\":\"billing-specialist\",\"task\":\"analyze_billing_query\",\"ticket_id\":\"TKT-1001\",\"payload\":{\"intent\":\"duplicate_charge\",\"query\":\"I was charged twice this month\"}}"
```

---

## 6. RAG

```text
knowledge/*.md
  → section-aware chunking (heading / numbered section, 900 chars, 120 overlap)
  → embeddings (local)
  → ChromaDB: novacart_knowledge
  → cosine similarity, optional topic metadata filter
  → Evidence(source, section, text, score)
  → specialist prompt
```

Every chunk stores `source`, `section`, `doc_type`, `topic`, and `company=NovaCart` metadata. Specialists can only cite retrieved chunks: evidence is attached to the result from the retrieval call, not generated by the model. If retrieval finds nothing, the specialist says more investigation/escalation is required instead of inventing an answer.

Embedding providers (`EMBEDDING_PROVIDER`):

| Value | Behaviour |
|---|---|
| `chromadb` (default) | Local ONNX `all-MiniLM-L6-v2`. Downloads the model once, then runs offline. |
| `ollama` | Uses `EMBEDDING_MODEL` through Ollama's `/api/embeddings`. |
| `hash` | Deterministic offline embedder for tests and air-gapped smoke checks. Lower semantic quality. |

Rebuild after editing documents:

```bash
python main.py ingest
# or
python -m retrieval.ingest
# or while the API runs
curl -X POST http://127.0.0.1:8000/knowledge/rebuild
```

Current index: **10 documents → 56 chunks**.

Inspect retrieval:

```bash
curl "http://127.0.0.1:8000/knowledge/search?q=duplicate%20charge%20refund&top_k=3"
```

---

## 7. Policy review

The reviewer receives the original query, the specialist answer, the specialist evidence, and the retrieved policy passages. It returns:

```json
{
  "compliant": false,
  "violations": [
    {
      "type": "UNSUPPORTED_PROMISE",
      "description": "Specialist promised refund within 24 hours."
    }
  ],
  "corrected_response": "We will review the duplicate charge and process any eligible refund according to our billing policy.",
  "requires_supervisor": true,
  "exception_requested": false
}
```

Violation types: `UNSUPPORTED_PROMISE`, `POLICY_VIOLATION`, `FABRICATED_GUARANTEE`, `INCORRECT_REFUND`, `INCORRECT_TIMELINE`, `UNAUTHORIZED_EXCEPTION`, `MISSING_EVIDENCE`, `UNSAFE_CLAIM`.

Two layers make this reliable:

1. **LLM review** against retrieved policy passages.
2. **Deterministic guardrail** (`detect_violations`) that scans the draft for forbidden promise/approval/credential patterns. If the model missed something, the guardrail forces `compliant=false`, and the correction is built from a policy sentence that was actually retrieved. Negated policy statements ("a refund arriving tomorrow is **not** a NovaCart commitment") are not flagged.

A policy-review failure (for example the model is unreachable) is an error; it never becomes an automatic pass.

---

## 8. Human-in-the-loop

- Policy review always produces a draft and a `PENDING` approval, because **every final response needs supervisor approval**.
- If an exception was requested, `approval_type` is `EXCEPTION`; otherwise `FINAL`.
- `POST /supervisor/decision` accepts `APPROVE`, `REJECT`, or `REVISE` with a supervisor name. A decision is only accepted while the ticket is `SUPERVISOR_REVIEW` with a pending approval.
- `APPROVE` builds the final response. For exceptions it explicitly names the approving supervisor and includes their note (as required by `exception_policy.md`).
- `REJECT` produces a policy-safe rejection notice. It never hides the rejection.
- `REVISE` requires supervisor notes, sends the ticket back to the assigned specialist over A2A with those notes, reruns policy review, and returns to a new supervisor pause (maximum two revisions).
- No code path lets the LLM create an approval. The only writer of `approval_state=APPROVED` is a successful human decision endpoint call.
- If `SUPERVISOR_TOKEN` is set, `POST /supervisor/decision`, `GET /approvals/pending`, `POST /tickets/{id}/respond` and `POST /tickets/{id}/resolve` require the matching `X-Supervisor-Token` header and otherwise answer `401 supervisor_unauthorized`. Empty keeps the local demo open, and `/health` reports which mode is active (`supervisor_auth: "open" | "token"`). The console asks for the code in the supervisor gate and stores it in this browser only.

n8n implements the pause with its **Wait** node in *On Webhook Call* mode. The resume URL is `$execution.resumeUrl`.

---

## 9. Ticket lifecycle

```text
RECEIVED
  → CLASSIFIED
  → ASSIGNED
  → SPECIALIST_PROCESSING
  → POLICY_REVIEW
  → SUPERVISOR_REVIEW
      → APPROVED → RESPONDED → RESOLVED
      → REJECTED → RESPONDED → RESOLVED
      → REVISE (specialist + policy review) → SUPERVISOR_REVIEW
  → ESCALATED (unknown query, A2A/specialist failure)
```

Every transition writes a row to `events` with a UTC timestamp and a human-readable message. Tickets, A2A tasks, evidence, policy results, drafts, approvals, and final responses persist in `data/tickets.db`.

---

## 10. n8n

Workflow file: `n8n/customer_support_workflow.json` (16 nodes). It was validated by importing it into n8n **2.35.7**. n8n 2.x imports a workflow as an unpublished draft; publish it in the editor before calling the production webhook.

```text
Webhook (Ticket Intake)
→ Normalize Intake
→ Create Ticket
→ Classify Query
→ Specialist Routed?
   ├─ yes → Fetch A2A Task
   └─ no
→ Policy Review
→ Check Exception
→ Wait for Supervisor (human)
→ Read Supervisor Decision
→ Record Supervisor Decision
→ Revision Requested?
   ├─ yes → back to "Wait for Supervisor"
   └─ no
→ Send Final Response
→ Resolve Ticket
→ Ticket Update
→ Return Response
```

### Import

```bash
# Optional: keep n8n's own database inside this project (validated this way)
set N8N_USER_FOLDER=./data/n8n
npx n8n import:workflow --input=n8n/customer_support_workflow.json
npx n8n start
```

On macOS/Linux use `export N8N_USER_FOLDER=./data/n8n`.

Alternatively import `n8n/customer_support_workflow.json` from the n8n UI (**Workflows → Import from File**).

### Configure

1. Start the Python API first: `python main.py serve`.
2. Set `NOVACART_API_URL=http://127.0.0.1:8000` in n8n's environment before starting it. The workflow expressions also fall back to that URL if the variable is absent.
3. Open n8n (default `http://localhost:5678`), complete the local owner setup, open the imported workflow, and click **Publish** (n8n 2.x replaced the Active toggle with Publish/Unpublish). Before publishing, the production webhook answers `404: webhook is not registered`; that is expected.
4. POST a ticket to the production webhook:

```bash
curl -X POST http://127.0.0.1:5678/webhook/novacart-support ^
  -H "Content-Type: application/json" ^
  -d "{\"customer_name\":\"Rahul\",\"customer_email\":\"rahul@example.com\",\"query\":\"I was charged twice this month.\"}"
```

The `Ticket Intake` webhook uses **Respond When Last Node Finishes**, so the caller receives the final tracked ticket. While the supervisor is deciding, the execution is paused at `Wait for Supervisor`.

### Supervisor decision

The Wait node is a real human gate:

1. Open the running execution in n8n and select **Wait for Supervisor**.
2. Copy its resume URL (`$execution.resumeUrl`).
3. Call it with the decision:

```bash
curl "http://localhost:5678/webhook-waiting/<resume-id>?token=<token>&decision=APPROVE&supervisor_name=Asha%20Rao&notes=Approved"
```

`decision` must be `APPROVE`, `REJECT`, or `REVISE`. `REVISE` requires `notes`. The workflow then records the decision through the API and either returns for another decision or sends/resolves the ticket.

> The n8n HTTP nodes, the importable workflow, and every backend endpoint they call are verified. The final n8n UI approval click is intentionally a manual human step and was not automated.

---

## 11. Configuration

Copy `.env.example` to `.env`. Nothing is hard-coded.

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.2` | Any locally pulled model (Llama 3.x, qwen, etc.) |
| `OLLAMA_TIMEOUT_SECONDS` | `180` | LLM request timeout |
| `EMBEDDING_PROVIDER` | `chromadb` | `chromadb`, `ollama`, or `hash` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Used by the `ollama` embedder |
| `CHROMA_PATH` | `./data/chroma` | ChromaDB persistence |
| `DATABASE_URL` | `sqlite:///./data/tickets.db` | SQLite file |
| `KNOWLEDGE_DIR` | `./knowledge` | Documents to ingest |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | FastAPI bind |
| `SUPERVISOR_TOKEN` | _(empty)_ | Optional access code for supervisor actions (`X-Supervisor-Token`) |
| `A2A_BASE_URL` | `http://127.0.0.1:8000` | Where agents send A2A tasks |
| `A2A_TIMEOUT_SECONDS` | `180` | A2A HTTP timeout |
| `N8N_BASE_URL` | `http://127.0.0.1:5678` | Reported by `/health` |
| `LOG_LEVEL` | `INFO` | Stage log level |
| `LOG_FILE` | `./data/logs/novacart.log` | Stage log file |
| `RETRIEVAL_TOP_K` | `4` | Specialist evidence chunks |

`.env` is ignored by Git; `.env.example` is committed.

---

## 12. Installation

Requirements: Windows (tested), Python 3.11+ (tested on 3.13), Ollama, Node.js 20+ only if you want n8n.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Start Ollama:

```bash
ollama serve
ollama pull llama3.2
curl http://127.0.0.1:11434/api/tags
```

Build the knowledge base:

```bash
python main.py ingest
```

Run the project — this single command is the whole app:

```bash
python main.py
```

It starts Ollama if it is not already serving, builds the knowledge base the first time, starts the API, and opens the interactive console in your browser. Press `Ctrl+C` to stop it.

- Interactive console (browser UI): `http://127.0.0.1:8000/`
- API: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health: `GET /health`

`python main.py serve` starts the same service without opening the browser (`--open` to open it, `--reload` while editing code, `--host`/`--port` to change the bind).

`/health` reports Ollama, model availability, SQLite, Chroma chunk count, n8n reachability, the supervisor auth mode (`open` or `token`), and a `ready` flag.

---

## 13. API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Interactive browser console for the whole workflow (also `/ui`) |
| `GET` | `/health` | Readiness of Ollama, SQLite, Chroma, n8n |
| `POST` | `/tickets` | Create a ticket |
| `GET` | `/tickets` | List recent tickets |
| `GET` | `/tickets/{ticket_id}` | Full ticket, evidence, policy result, approval, timeline |
| `POST` | `/classify` | Classify and route over A2A |
| `POST` | `/policy/review` | Policy review + draft + approval request |
| `POST` | `/a2a/tasks` | A2A task submission |
| `GET` | `/a2a/tasks/{task_id}` | A2A task lookup |
| `GET` | `/a2a/agents` | Agent discovery |
| `POST` | `/supervisor/decision` | `APPROVE` / `REJECT` / `REVISE` |
| `GET` | `/approvals/pending` | Pending supervisor queue |
| `POST` | `/tickets/{ticket_id}/respond` | Mark the approved/rejected response delivered |
| `POST` | `/tickets/{ticket_id}/resolve` | Close the ticket |
| `POST` | `/knowledge/rebuild` | Rebuild ChromaDB |
| `POST` | `/knowledge/ensure` | Build only if empty |
| `GET` | `/knowledge/search?q=...` | Inspect retrieved evidence |

Example:

```bash
curl -X POST http://127.0.0.1:8000/tickets -H "Content-Type: application/json" -d "{\"customer_name\":\"Rahul\",\"query\":\"I was charged twice this month.\"}"
curl -X POST http://127.0.0.1:8000/classify -H "Content-Type: application/json" -d "{\"ticket_id\":\"TKT-1001\"}"
curl -X POST http://127.0.0.1:8000/policy/review -H "Content-Type: application/json" -d "{\"ticket_id\":\"TKT-1001\"}"
curl http://127.0.0.1:8000/approvals/pending
curl -X POST http://127.0.0.1:8000/supervisor/decision -H "Content-Type: application/json" -d "{\"ticket_id\":\"TKT-1001\",\"decision\":\"APPROVE\",\"supervisor_name\":\"Asha Rao\",\"notes\":\"Approved after review.\"}"
curl -X POST http://127.0.0.1:8000/tickets/TKT-1001/respond
curl -X POST http://127.0.0.1:8000/tickets/TKT-1001/resolve
```

Errors are returned as meaningful JSON, never silent successes:

```json
{
  "error": "ollama_unavailable",
  "detail": "Ollama is unavailable at http://127.0.0.1:11434. Start it with `ollama serve`.",
  "ticket_id": "TKT-1001"
}
```

---

## 14. Running the workflow in the console

### The console is the interface

Run `python main.py` and the browser opens at `http://127.0.0.1:8000/` (or go there yourself). Everything the system does is driven from that page — the CLI and Swagger are optional debugging surfaces, not the product.

1. Enter a customer name and query, or pick an example chip, then press **Process ticket**. The console creates the ticket, runs classification, sends the real HTTP A2A task, and runs policy review, marking each stage in the stepper.
2. Review the classification, the specialist answer with its cited evidence, and the policy violations plus corrected draft.
3. In **Supervisor gate**, enter your name and notes, then **Approve**, **Request revision**, or **Reject**. Nothing is delivered before that human decision.
4. Press **Deliver & resolve** to call `POST /tickets/{id}/respond` and `POST /tickets/{id}/resolve`.
5. **Pending approvals** lists every ticket waiting for a human decision, so a supervisor does not have to hunt through recent tickets. It refreshes with the readiness pill.
6. **Recent tickets** lists stored tickets; open one to continue an unfinished workflow or inspect its timeline. The header shows live Ollama/Chroma readiness.

The console is one static file (`api/ui/index.html`) served by FastAPI. It calls the same public endpoints as the CLI and n8n, so it is a client of the system rather than a shortcut into it.

Tickets are linkable: `http://127.0.0.1:8000/#TKT-1005` opens that ticket directly, and `http://127.0.0.1:8000/#TKT-1005/gate` jumps straight to its supervisor gate — handy when several people share one demo machine.

### Optional: command-line run

Only useful for logs in a terminal; it is not needed for the UI.

Interactive:

```bash
python main.py demo
```

Non-interactive (records the given human decision):

```bash
python main.py demo --customer Rahul ^
  --query "I know refunds are not allowed after 30 days, but please make an exception for my duplicate charge." ^
  --decision APPROVE --supervisor "Asha Rao" ^
  --notes "One-time goodwill exception approved for this demo."
```

The demo prints ticket ID, classification, selected specialist, A2A task ID, retrieved evidence, specialist response, policy review, supervisor requirement, final response, ticket status, and the full event timeline.

Verified run (real Ollama `llama3.2`):

```text
Category:            POLICY_EXCEPTION
Priority:            HIGH
Exception requested: True
Selected specialist: billing-specialist
A2A status:          COMPLETED
Evidence:            refund_policy.md §3.1, refund_policy.md §2.1,
                     refund_faq.md §1.2, billing_policy.md §3.2
Policy review:       compliant=False, 1 violation
Supervisor:          EXCEPTION approval required
Decision:            Asha Rao → APPROVE
Final status:        RESOLVED
```

---

## 15. Tests

```bash
pytest                  # everything (3 tests call the real local Ollama model)
pytest -m "not integration"   # offline, deterministic
pytest -m integration    # real Ollama classifier checks
```

**Result: 59 passed** (56 offline + 3 real-Ollama integration tests).

Every push runs the same offline suite in GitHub Actions (`.github/workflows/ci.yml`), together with `ruff check .` and `mypy`. Run them locally with:

```bash
pip install -r requirements-dev.txt
ruff check .
mypy
pytest -m "not integration"
```

Coverage maps to the required scenarios:

| Test | File |
|---|---|
| Product query → Product Specialist | `test_classifier.py`, `test_integration_llm.py` |
| Billing query → Billing Specialist | `test_classifier.py`, `test_integration_llm.py` |
| Unsupported promise corrected | `test_policy_reviewer.py`, `test_api.py` |
| Exception requires supervisor | `test_classifier.py`, `test_policy_reviewer.py`, `test_api.py` |
| Unknown / escalation | `test_classifier.py`, `test_api.py` |
| A2A over HTTP | `test_a2a.py` |
| RAG evidence | `test_rag.py` |
| Policy compliance / correction | `test_policy_reviewer.py` |
| Revision path | `test_api.py` |
| Routing hint word boundaries | `test_routing.py` |
| Approval text sanitization | `test_approval_service.py` |
| Evaluation metrics | `test_evaluation.py` |
| Interactive console is served | `test_api.py` |
| Messy LLM JSON (`null` confidence) | `test_schemas.py` |
| Prompt delimiters cannot be closed by customer text | `test_guards.py` |
| Guardrail still flags an injected "approved" promise | `test_guards.py` |
| Supervisor access code: 401 without it, 200 with it | `test_guards.py` |
| SQLite schema version and indexes exist | `test_guards.py` |

Tests use an isolated SQLite file, a temporary Chroma collection, and the offline `hash` embedder. LLM calls are replaced with scripted test doubles only inside tests; production code always calls Ollama.

---

## 16. Evaluation harness

The harness measures the two things a viva usually probes: classification correctness and retrieval grounding. All cases are readable JSON, so an examiner can add one live.

```bash
python -m evaluation.run_eval                  # classifier + RAG
python -m evaluation.run_eval --mode classifier
python -m evaluation.run_eval --mode rag
python -m evaluation.run_eval --strict         # exit 1 below 80% on a main metric
```

Datasets:

- `evaluation/datasets/classifier_cases.json` — 14 labeled tickets covering every category, specialist routing, exception/escalation flags, and an empty-query error case.
- `evaluation/datasets/rag_cases.json` — 10 labeled questions with expected source documents and required keywords.

Metrics:

| Part | Metrics |
|---|---|
| Classifier | category accuracy, specialist routing accuracy, exception-flag accuracy, escalation-flag accuracy, mean confidence, mean latency |
| RAG | source hit@k, keyword coverage, MRR, mean latency |

Verified run on this machine (real Ollama `llama3.2`, Chroma MiniLM):

```text
Classifier (14 cases)
  category accuracy : 13/13 (100.0%)
  routing accuracy  : 13/13 (100.0%)
  exception flag    : 13/13 (100.0%)
  escalation flag   : 13/13 (100.0%)
  mean confidence   : 0.8323
  mean latency      : ~1.0 s

RAG (10 cases, top_k=4)
  source hit@4      : 10/10 (100.0%)
  keyword coverage  : 10/10 (100.0%)
  MRR               : 1.0
  mean latency      : ~0.55 s
```

Every case's expected and actual values are written to `data/eval/report.json`, so failures can be discussed instead of hidden. The harness already earned its keep: it exposed a substring routing bug where the product hint `"led"` matched the word `"failed"` and sent a generic complaint to the Product Specialist. Routing now uses whole-word matching (`agents/routing.py`), with a regression test.

> The RAG set is small and curated over 56 chunks. Treat 100% as a sanity check that the indexed NovaCart knowledge is retrievable, not as a general retrieval benchmark. Latency varies with the machine, model, and warm state.

## 17. Logging

Stage logs appear on the console and in `data/logs/novacart.log`:

```text
[TICKET] TKT-1001 received
[CLASSIFIER] category=POLICY_EXCEPTION
[CLASSIFIER] intent=refund_exception priority=HIGH specialist=billing-specialist confidence=0.96
[A2A] routing to billing-specialist
[A2A] billing-specialist received task TASK-4B1D9BA2343C for TKT-1001
[RAG] retrieved 4 evidence chunks
[RAG] sources=refund_policy.md,refund_faq.md,billing_policy.md
[SPECIALIST] response generated
[POLICY] checking response
[POLICY] compliant=false
[POLICY] corrected unsupported content: 1 violation(s)
[SUPERVISOR] approval required (EXCEPTION)
[SUPERVISOR] exception approved by Asha Rao
[TICKET] TKT-1001 responded
[TICKET] TKT-1001 resolved
```

---

## 18. Troubleshooting

| Symptom | Fix |
|---|---|
| `/health` says `ollama: unavailable` | Run `ollama serve` and check `OLLAMA_BASE_URL`. |
| `/health` says `model_missing:llama3.2` | `ollama pull llama3.2`, or set `OLLAMA_MODEL` to a model you have. |
| `knowledge_chunks: 0` | Run `python main.py ingest` or `POST /knowledge/rebuild`. |
| First ingest is slow / needs internet | Chroma downloads the ONNX MiniLM model once. For offline use set `EMBEDDING_PROVIDER=hash` and rebuild. |
| Retrieval quality dropped after changing embedder | Rebuild the index; embeddings must match. |
| `A2A service is unavailable` | Start the API (`python main.py serve`) or point `A2A_BASE_URL` at the standalone A2A service. |
| `unknown_agent` | The receiver name is not registered; check `GET /a2a/agents`. |
| Policy review returns `missing_evidence` | Rebuild the knowledge base; policy documents must be indexed. |
| n8n cannot reach the API | Set `NOVACART_API_URL`, start the API, and use `host.docker.internal` instead of `127.0.0.1` if n8n runs in Docker. |
| n8n webhook call hangs | Expected: the workflow waits for supervisor approval. Resume the Wait node. |
| `$env` access blocked in n8n | Set `N8N_BLOCK_ENV_ACCESS_IN_NODE=false` or edit the HTTP URLs directly. |
| Supervisor decision returns `no_pending_approval` | Run policy review first; a decision is only accepted for a pending ticket. |
| Revision fails with `revision_limit` | Each ticket allows two revisions; approve or reject instead. |
| Invalid LLM JSON | The client retries once with a repair instruction, then returns `invalid_llm_output`. Try a stronger local model if it repeats. |

---

## 19. Known limitations

- The default deployment runs the API and A2A endpoint in one process. The network hop is real HTTP, and `a2a/server.py` can run separately, but the default is a single service for simple local setup.
- Supervisor identity is recorded, not authenticated. `SUPERVISOR_TOKEN` gates the supervisor actions behind a shared access code, but a production system needs real SSO and per-user roles.
- SQLite and ChromaDB are local single-node stores.
- The n8n approval step requires a human to copy the Wait node's resume URL (or send it to a supervisor out-of-band), and the workflow must be published in the n8n editor before its production webhook exists. No email/Slack credentials are bundled, and the in-UI publish/approval click was not automated.
- `llama3.2` output can vary; the deterministic guardrail protects the critical promise/approval rules, but answer wording changes between runs.
- Knowledge is English-only and intentionally small for a college demonstration.
- n8n itself is an external service. The workflow file is validated by import; starting n8n and clicking the approval are documented manual steps.
- The evaluation datasets are small curated sets (14 classifier cases, 10 RAG cases) for viva demonstration and regression checks, not a statistical benchmark.

---

## 20. Company facts vs general knowledge

All NovaCart documents are clearly marked fictional. They contain the company-specific facts agents may use: plan prices (Basic 499 INR, Plus 899 INR, Family 1299 INR), Hub setup steps and LED behaviour, duplicate-charge investigation (2 business days), refund submission (5–7 business days), the 30-day refund window, the 48-hour cancellation rule, supervisor-only exceptions, and escalation rules.

Agents are instructed to answer only from retrieved company evidence. General knowledge cannot override NovaCart policy; the policy reviewer checks the final wording against retrieved policy passages. NovaCart is a fictional company created for this assignment.
