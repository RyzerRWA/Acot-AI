# ACOT

ACOT is a Dubai real estate platform for property research, buyer conversations and agent workflows. Buyers can search projects, compare recorded sales and registered rents, ask investment questions and continue by text or voice. Agents can manage leads, chat with buyers and generate property videos from the lead chat.

This README covers the full local application. It lives in the Python AI repository, alongside separate checkouts for the web frontend, NestJS backend and admin app.

## Services

| Checkout | Local address | Responsibility |
| --- | --- | --- |
| `acout-frontend` | `http://localhost:3000` | Next.js buyer and agent experience. Renders chat, project cards, tables, charts and video links. |
| `ACOT-BACKEND` | `http://localhost:4000` | NestJS gateway for authentication, conversations, lead access, voice, subscription accounting and video sharing. |
| `Acot-AI-` | `http://127.0.0.1:8080` | FastAPI chat, semantic planning, retrieval, calculations, response generation and account summaries. Entry point `api:app`. |
| `Acot-AI-` video service | `http://127.0.0.1:8090` | Separate FastAPI process for video prompts, jobs, rendering and files. Entry point `video_api:app`. |
| `acot-admin` | `http://localhost:3001` when started on that port | Separate Next.js admin app. |

```mermaid
flowchart LR
    Buyer[Buyer or agent] --> Web[Next.js frontend]
    Admin[Next.js admin] --> Nest[NestJS gateway]
    Web --> Nest
    Nest -->|Chat and SSE| Chat[FastAPI chat on 8080]
    Nest -->|Video prompt and jobs| Video[FastAPI video on 8090]
    Nest -->|Accounts, conversations and leads| DB[(PostgreSQL)]
    Chat -->|Catalog, records and vectors| DB
    Chat -->|Planning and grounded answers| OpenAI[Configured OpenAI model]
    Video -->|Project facts and photos| DB
    Video -->|Optional narration and motion| Media[Google Cloud TTS and Grok via Runway]
    Video --> MP4[Rendered MP4]
    MP4 --> Nest
```

The frontend calls NestJS. Keep both Python services on internal addresses. The separate video process isolates rendering work from chat streaming.

## Chat and voice flow

1. The web app sends the question and selected conversation to NestJS. Voice input can be transcribed through the Nest voice API.
2. NestJS applies the relevant access and subscription rules, then calls the Python chat API. Streaming requests use `POST /api/ask/stream`.
3. The semantic planner in `app/answers/turn_resolve.py` identifies the requested action, evidence source, entities and explicit constraints. `app/answers/semantic_contract.py` validates the execution plan, including supported dependent actions.
4. `run.py` dispatches the current operation. Conversation memory supplies applicable context, including earlier project IDs, result ordering and active filters.
5. The selected handler loads evidence. Catalog and transaction questions typically use scoped PostgreSQL queries. Brochure and document questions can use embedding retrieval. Calculations use deterministic functions where supported. Public-source fallback follows its existing policy and can be configured separately.
6. A structured formatter or the RAG answer chain writes the candidate. When enabled, the response judge reviews it against the request and evidence and can trigger one correction cycle before delivery.
7. The API sends SSE events for progress, text and the completed response. The frontend renders the accompanying structured data. Voice mode can also emit speech events. Conversation state and usage are carried through the existing finalization path.

Account summaries run through separate endpoints and use the configured OpenAI key and chat model. They are distinct from the active conversation state used to interpret follow-ups.

### What buyers can ask

- **Property search and details.** Find projects by community, developer, property type, bedroom count, budget and completion status wherever those filters can be verified.
- **Market evidence.** Compare recorded sales, registered rents, price medians and transaction counts for explicit scopes and periods.
- **Recommendations.** Compare suitable developments or communities, explain practical trade-offs, and carry selected projects into follow-ups.
- **Financial scenarios.** Calculate supported figures such as gross yield, net operating income or mortgage scenarios when the necessary inputs are available.
- **Project documents.** Ask about available brochures, floor plans or other retrieved passages.

Recorded sale medians and registered rents describe historical evidence. Current asking prices, availability and viewing times require current unit-level confirmation. An indicative gross yield excludes costs and vacancy. When evidence is incomplete, the answer should explain the specific limitation.

## Property video flow

1. An agent opens a lead chat and selects **Generate video**. NestJS checks lead access and calls the video service for the editable project prompt.
2. The agent uses the suggestions or enters project or community names manually, then chooses the narration settings.
3. The video service resolves the selected projects in the catalog and assembles facts and photos. A named project can be rendered on its own. A comparison needs at least two qualifying projects. Ambiguous names and incomplete data are reported to the agent.
4. The service builds template narration, optionally creates Google Cloud TTS audio, and renders the MP4 with Pillow and FFmpeg. Grok Imagine Video 1.5 Lite via Runway can animate selected photos into five-second 720p clips. Missing credentials, disabled motion or a failed generation leave the photos on the local FFmpeg motion path. Agent Reels use the 1080 × 1920 layout with a closing agent card when the job includes agent details.
5. NestJS exposes job status, preview/download and send-to-chat actions. The agent can preview the video before sharing it with the buyer.

Video jobs move through `queued`, `rendering`, `ready` or `failed`. The Python job registry is in memory and the renderer writes files to `VIDEO_OUTPUT_DIR` when set. Keep job routing and file storage in mind when restarting or scaling the video service.

## Local setup

Use Node.js 22 or newer for the JavaScript services. Python 3.12 matches the AI Docker image. Use an approved PostgreSQL environment that already contains the catalog, sales, leases, and application schemas. The repo's example schema alone does not populate the live PropAI records.

From the `Acot-AI-` checkout, create a virtual environment if you do not already have one.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, activate it with `source .venv/bin/activate`. Install each JavaScript checkout's dependencies from its own directory with `npm ci` when its lockfile is available.

### Configuration

Set values in the appropriate local env file or process environment. The variables below are starting points. Reuse your team's configuration for authentication, storage and other integrations. Keep secrets out of Git and browser-facing variables.

| Where | Setting | Purpose |
| --- | --- | --- |
| Python AI `.env` | `DATABASE_URL` | PostgreSQL connection string for the AI and video data paths. |
| Python AI `.env` | `CORE_DATABASE_URL` | Optional. Users, chats and agents, once they are in a different database from the market data in `DATABASE_URL`. Leave it out while there is one database. |
| Python AI `.env` | `OPENAI_API_KEY`, `OPENAI_MODEL` | OpenAI credentials and configured chat model. `OPENAI_BASE_URL` defaults to `https://api.openai.com/v1`. |
| Python AI `.env` | `ACOT_RESPONSE_JUDGE_ENABLED=0` | The judge is off by default. Use `1` on an isolated local AI process for judge-enabled QA. |
| Python AI `.env` | `ACOT_PUBLIC_SEARCH` | Controls public-source fallback. |
| Python AI `.env` | `MARKET_REFRESH_ENABLED=false` | Disables the scheduled market refresh for a local test. |
| Python video process | `VIDEO_OUTPUT_DIR`, `VIDEO_WIDTH`, `VIDEO_HEIGHT` | Output storage and default render dimensions. Agent Reels use the portrait dimensions described above. |
| Python video process | `GOOGLE_CLOUD_API_KEY` or `GOOGLE_APPLICATION_CREDENTIALS` | Optional narration credentials. |
| Python video process | `RUNWAYML_API_SECRET`, `VIDEO_GROK_ENABLED`, `VIDEO_GROK_MAX_SHOTS` | Optional paid motion. Set the Runway developer key in the Python service's local `.env` and restart the video process. Set `VIDEO_GROK_ENABLED=false` to disable it. The default limit is two new clips for a cinematic video without amenity photos and three otherwise. Cached clips are reused. |
| NestJS `.env` | `DATABASE_URL`, `PORT=4000` | Application data and gateway port. |
| NestJS `.env` | `AI_API_URL=http://127.0.0.1:8080`, `VIDEO_API_URL=http://127.0.0.1:8090` | Local Python services. Set the URLs explicitly to test locally. |
| NestJS and Python video | `VIDEO_INTERNAL_KEY` | Shared value when internal video API authentication is enabled. |
| Frontend `.env.local` | `NEXT_PUBLIC_BACKEND_URL=http://localhost:4000` | Browser-facing NestJS address. Restart Next.js after changing it. |
| Admin environment | `ACOT_BACKEND_URL=http://localhost:4000` | NestJS address used by the admin app. |

### Start the services

Run one command in each service's checkout. Activate the Python environment in both Python terminals.

| Working directory | Command |
| --- | --- |
| `Acot-AI-` | `python -m uvicorn api:app --host 127.0.0.1 --port 8080` |
| `Acot-AI-` | `python -m uvicorn video_api:app --host 127.0.0.1 --port 8090` |
| `ACOT-BACKEND` | `npm run dev` |
| `acout-frontend` | `npm run dev` |
| `acot-admin` (optional) | `npm run dev -- --port 3001` |

Open `http://localhost:3000` for buyer and agent testing. When a port is already in use, check which process owns it and reuse the healthy ACOT service if it is the intended instance.

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
Invoke-RestMethod http://127.0.0.1:8090/api/video/health
```

If the video service requires an internal key, include the configured `X-Video-Key` header for protected routes. If the health checks work but the web app reports a network error, check the frontend's NestJS address and the NestJS service logs.

## API entry points

| Service | Endpoint | Use |
| --- | --- | --- |
| Python chat | `POST /api/ask` | Complete JSON answer. |
| Python chat | `POST /api/ask/stream` | SSE chat response. Reuse the session ID across follow-ups. |
| Python chat | `GET /api/account/summary/{user_id}` | Account summary. |
| Python chat | `POST /api/account/summary/refresh/{user_id}` | Refresh the account summary. |
| Python chat | `DELETE /api/session/{session_id}` | Clear the selected chat session. |
| Python video | `GET /api/video/prompt/{user_id}` | Video prompt suggestions for NestJS. |
| Python video | `POST /api/video/jobs` | Create a render job. |
| Python video | `GET /api/video/jobs/{job_id}`, `GET /api/video/files/{filename}` | Poll the job and serve its output. |
| NestJS video | `/agent/leads/{leadId}/video` | Agent gateway prefix for `prompt`, `jobs`, job status, `file` and `send`. |

For local request schemas, open the Python services' `/docs` pages.

## Data, code and operations

| Path | Responsibility |
| --- | --- |
| [`api.py`](api.py), [`run.py`](run.py) | Service lifecycle, chat pipeline, response and SSE contracts. |
| [`app/answers/`](app/answers/) | Semantic planning, scope validation, recommendation and comparison writers, financial explanations and the response judge. |
| [`app/memory/`](app/memory/) | Conversation state, buyer context references and previously displayed results. |
| [`app/retrieval/`](app/retrieval/), [`app/database/`](app/database/) | PostgreSQL pools, catalog and transaction retrieval, structured and vector search. |
| [`app/rag/`](app/rag/), [`app/listings/`](app/listings/) | RAG chains, embedding ingestion and validated listing tools. |
| [`app/intelligence/`](app/intelligence/), [`app/subscription/`](app/subscription/) | Account summaries, investment analysis and AI usage tracking. |
| [`video_api.py`](video_api.py), [`app/Viedo_generation/`](app/Viedo_generation/) | Video API, prompt resolution, job execution, narration, motion, render and storage. The directory keeps its existing spelling. |
| [`db/`](db/), [`migrations/`](migrations/), [`scripts/`](scripts/) | Schema examples, migrations, ingestion and maintenance utilities. |

The live property data includes `propai_projects`, `propai_project_images`, `propai_sales` and `propai_rents`. Project identity and scope matter because names can recur across communities. Vector search uses MiniLM embeddings in the supported retrieval paths. [`db/schema.sql`](db/schema.sql) documents array-backed similarity functions, and [`migrations/001_pgvector.sql`](migrations/001_pgvector.sql) provides an optional legacy schema conversion to `vector(384)`. Check the target schema before applying a migration.

[`app/market_refresh.py`](app/market_refresh.py) coordinates scheduled market refresh and missing-embedding backfill where configured. [`scripts/embed_propai_tables.py`](scripts/embed_propai_tables.py) provides manual backfill. Use the intended database environment for refresh, ingestion or migration work.

The chat deployment definitions are in [`Docker/Dockerfile`](Docker/Dockerfile), [`cloudbuild.yaml`](cloudbuild.yaml) and [`scripts/cloud-run-safe-deploy.sh`](scripts/cloud-run-safe-deploy.sh). The local run commands above do not deploy services.

## Tests and troubleshooting

```powershell
python -m pip install pytest
python -m pytest tests/test_recommend.py tests/test_semantic_contract.py tests/test_response_validation.py
```

Run `python -m pytest tests` for the broader Python suite. NestJS and the Next.js frontend define their own `npm test` commands. Some tests use fixtures. Verify real behavior with a local SSE session that uses the intended database and model configuration.

For evaluation setup, see [`evals/README.md`](evals/README.md). It covers Promptfoo and DeepEval checks, Phoenix trace capture and live semantic replay with Langfuse metadata. Model-backed replay uses the configured provider. For performance testing, see [`performance/K6_REPORT.md`](performance/K6_REPORT.md).

A useful end-to-end smoke test is to ask for a project shortlist, refer to two of its positions, request their registered rents, and then change only the price cap. Check the returned IDs, periods and filters at each turn. For video, check prompt suggestions, job completion, preview and playback of the shared video in buyer chat.

## Additional documentation

- [AI architecture notes](docs/ARCHITECTURE.md)
- [Property video design and workflow](docs/VIDEO_GENERATION.md)
- [Question examples](Question.txt)

## License

This project is proprietary and confidential. All rights reserved by Ryzer RWA / ACOT AI.
