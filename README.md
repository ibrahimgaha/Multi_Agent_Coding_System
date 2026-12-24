# Multi-Agent Coding System

The default Compose setup runs the Phase 2 planning and analysis workflow. Phase 3 adds opt-in, isolated implementation, testing and review through separate A2A services. See [Phase 3 setup and limitations](docs/phase3.md).

## Windows quick start

Install Python 3.12, Node.js 22.12 or newer, and Docker Desktop with Compose v2. From the project root, create the environment file only if it does not already exist.

```powershell
if (-not (Test-Path .env)) { python scripts/setup_env.py }
notepad .env
```

For GroqCloud, set `LLM_PROVIDER=groq`, `LLM_MODEL=openai/gpt-oss-120b`, and `GROQ_API_KEY` to your key. Keep the key in the ignored `.env` file. OpenAI and xAI can also be selected with their respective keys. Task creation returns a configuration error until a provider and model are configured. Existing environment files are never overwritten by the setup script.

```powershell
docker compose up --build
```

Open the dashboard at http://localhost:18080 by default. Set `FRONTEND_PORT` in `.env` to use another available host port. API docs are at http://localhost:8000/docs, and the agent card is at http://localhost:9999/.well-known/agent-card.json. PostgreSQL is bound to port 5433 and Redis to 6380. Use `docker compose --profile observability up --build` to also start the optional Langfuse stack. Application tracing is not connected yet.

For an optional local model, set `LLM_PROVIDER=ollama`, `LLM_MODEL` to an installed model supporting structured output, and `OLLAMA_BASE_URL=http://host.docker.internal:11434` for Docker. Ollama is optional and is never started by Compose.

## Local development

From the root, start the infrastructure and install the backend.

```powershell
docker compose up -d postgres redis
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e "./backend[dev]"
Push-Location backend
..\.venv\Scripts\python.exe -m app.server
```

Run the independent agent in another terminal from the root.

```powershell
Push-Location backend
..\.venv\Scripts\python.exe -m uvicorn app.development_agent:app --host 127.0.0.1 --port 9999
```

Run the frontend in another terminal.

```powershell
Push-Location frontend
npm ci
npm run dev
```

The local API reads the root `.env`. Set the local `DATABASE_URL` port to 5433 and `REDIS_URL` port to 6380 when using the Compose infrastructure. Preserve the database password in the URL. Use `OLLAMA_BASE_URL=http://localhost:11434` for a host-based Ollama server. The API entry point uses a Windows selector event loop for async psycopg. The agent can run independently and does not require PostgreSQL or Redis.

## Check the workflow

Create a task in the dashboard. Answer clarification questions when prompted, review the plan, then explicitly approve or reject it. In the default setup, approval calls the agent over A2A and displays its analysis. The Phase 3 override also runs isolated implementation, testing and review. A separate approval requires a user-supplied branch name before the Deployment Agent pushes to GitHub. Configure the backend-only `GITHUB_TOKEN` and `GITHUB_REPOSITORY_URL` for this step. Requests wait for model and agent responses.

The browser generates a random workspace key stored in local storage. The API hashes it to scope task access. Anyone with that key can access and approve the workspace tasks. Clearing browser storage loses access. This is a local capability mechanism and does not provide user accounts or production authentication. Keep the service bound to trusted local interfaces.

## Checkpoints and tests

The first task request initializes LangGraph checkpoint tables and the task ownership index in PostgreSQL. The database user needs permission to create tables and indexes. Failed initialization returns a clear 503 response. Checkpoints are never replaced with in-memory storage.

```powershell
Push-Location backend
..\.venv\Scripts\python.exe -m pytest
..\.venv\Scripts\python.exe -m ruff check .
Pop-Location
Push-Location frontend
npm run build
Pop-Location
docker compose --env-file .env.example --profile observability config --quiet
```

The default tests use controlled model responses. The A2A test starts a real HTTP server and exercises SDK discovery and task messaging. The PostgreSQL test is opt-in. Point it at a **disposable** database since it creates tables and writes checkpoints.

```powershell
$env:TEST_DATABASE_URL = "postgresql+psycopg://USER:PASSWORD@localhost:5433/TEST_DATABASE"
Push-Location backend
..\.venv\Scripts\python.exe -m pytest tests/test_postgres.py
Pop-Location
Remove-Item Env:TEST_DATABASE_URL
```

Create the disposable database first. The test closes and recreates the application to verify resume from PostgreSQL and workspace isolation. Do not point it at a shared or production database.

## API

Task and chat routes require an `X-Workspace-Key` header containing 64 lowercase hexadecimal characters. The dashboard manages it automatically.

| Method | Route | Purpose |
| --- | --- | --- |
| POST | `/api/v1/tasks` | Create a task with `request` and optional `acceptance_criteria` |
| GET | `/api/v1/tasks` | List the workspace's latest 50 tasks |
| GET | `/api/v1/tasks/{task_id}` | Read task state |
| GET | `/api/v1/tasks/{task_id}/plan` | Read the plan |
| POST | `/api/v1/chat` | Answer clarification with `task_id` and `message` |
| POST | `/api/v1/tasks/{task_id}/approve` | Approve the pending plan |
| POST | `/api/v1/tasks/{task_id}/reject` | Reject the pending plan |

`/health` and `/api/v1/system/status` remain available. Model failures are recorded in task status. Missing provider configuration or unavailable checkpoint storage returns 503. Invalid transitions return 409, and tasks belonging to another workspace return 404.

## Scope

The development service keeps its own A2A task records in memory. The orchestrator persists its state in PostgreSQL. Phase 3 adds isolated code changes, testing, review and explicitly approved GitHub branch pushes. Automatic merging and production deployment are outside its scope. See [Phase 3 execution](docs/phase3.md) for setup and security limitations.

See [architecture](docs/architecture.md) and [implementation plan](docs/implementation_plan.md) for the flow and next steps.
