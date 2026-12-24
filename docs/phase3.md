# Phase 3 execution

The default Compose file retains the Phase 2 analysis-only workflow. The Phase 3 override enables execution against a separately configured source directory. The original source is mounted read-only. Changes stay in a task-specific workspace and are pushed to GitHub only after explicit deployment approval.

## Workflow

LangGraph assesses the request, clarifies it, proposes a plan and waits for approval. The existing Development Agent first returns its analysis. The graph then snapshots supported source files, calls the Development Agent to select and edit files, calls the Testing Agent to add tests and execute pytest, and calls the Code Review Agent to inspect the diff. Failed tests and critical review findings route back to development. The repair count is bounded by `MAX_REPAIRS` from 0 to 3. An unresolved failure stops the task.

The three execution services communicate through A2A JSON-RPC and return validated artifacts. The graph records results, timings, test output and repair attempts in PostgreSQL checkpoints. Task snapshots and diffs do not require Git. A deterministic Deployment Agent prepares a separate checkout only after the user approves a named branch. It never merges or deploys to production.

## Setup

Use Docker Desktop with Linux containers. Choose a source directory outside the task workspace. Configure the following variables in the environment or ignored root `.env` file. Use a randomly generated, private value for `SANDBOX_TOKEN` and never commit it.

| Variable | Purpose |
| --- | --- |
| `REPOSITORY_HOST_ROOT` | Absolute host path to the source repository |
| `SANDBOX_TOKEN` | Shared secret for signed worker requests and the runner |
| `GITHUB_REPOSITORY_URL` | HTTPS GitHub repository URL, defaulting to the configured example repository |
| `GITHUB_TOKEN` | Backend-only GitHub token with Contents write permission for the target repository |
| `SANDBOX_TIMEOUT_SECONDS` | Maximum pytest runtime, 5–600 seconds, default 120 |
| `MAX_REPAIRS` | Maximum repair attempts, 0–3, default 3 |
| `LLM_PROVIDER`, `LLM_MODEL` | Existing model provider and model configuration |
| `GROQ_API_KEY` | Required when using GroqCloud |
| `GROQ_TOKEN_BUDGET` | Token allowance for the configured Groq tier, default 8000 |
| `GROQ_BUDGET_UTILIZATION` | Fraction used for estimated input plus output, default 0.85 |
| `GROQ_OUTPUT_TOKENS` | Maximum completion allowance, default 1536 |
| `GROQ_EDIT_OUTPUT_TOKENS` | Per-edit completion allowance, default and maximum 2048 |
| `GROQ_CONTEXT_RETRIES` | Maximum batch split depth after a size rejection, default 4 |
| `GROQ_RATE_RETRIES` | Maximum temporary rate-limit retries, default 2 |
| `GROQ_MAX_BACKOFF_SECONDS` | Maximum wait for a temporary rate limit, default 65 |
| `EXECUTION_AGENT_TIMEOUT_SECONDS` | Timeout for a batched execution agent call, default 1800 |
| `GROQ_REDIS_LOCK` | Serialize Groq calls for the same key and model through Redis, enabled in Compose |

Groq token counts are estimates using the serialized messages and tool schema, with
headroom for tokenization differences. The output allowance is sent to the provider.
Development processes files sequentially and supplies prior changes as budget permits.
Existing larger files use exact patches. Truncated completions are never applied.
An edit can retry as a smaller patch or with safely focused source when possible.
Size rejections split selection batches of complete files. A file that cannot fit on its own
requires a narrower task, a smaller file, or a larger provider allowance. Temporary
rate limits use bounded backoff. Execution history records the estimates and
sanitized provider diagnostics for each attempt. Local runs can enable the Redis
lock with `GROQ_REDIS_LOCK=true` and a reachable `REDIS_URL`.

Generate a token locally with a cryptographically secure generator and store it privately. Build the fixed pytest image before starting the services.

```powershell
docker build -t coding-system-pytest:phase3 -f backend/Dockerfile.sandbox backend
docker compose -f docker-compose.yml -f docker-compose.phase3.yml up --build
```

The override starts the test and review agents and the internal sandbox runner. The runner alone receives the Docker socket. Its access is effectively administrative on the Docker host, so deploy it only on a trusted local machine. Do not expose the runner or agents to the public network. The task volume persists across restarts. Manage its retention and back it up before removing it.

The sandbox uses a fixed pytest command, no network, a read-only container root, an unprivileged user, dropped capabilities, CPU, memory and PID limits, and a timeout. A temporary container and volume are removed after execution. The included image contains pytest and its dependencies only. Build a compatible image under the same tag with the project’s dependencies when required. No package installation runs inside the sandbox.

## Repository tools and security

The snapshot includes bounded UTF-8 files with supported extensions and selected filenames. The tools list, search, read, create and modify files under the task workspace. They reject traversal, absolute paths, links, hidden paths, sensitive filenames and recognizable credential material. Deletions require the exact relative path in the task’s `allowed_deletions` list. The Testing Agent can add test files only. Credentials in arbitrary source content cannot be detected reliably, so review the source before enabling external model access. Selected source and diffs are sent to the configured model provider.

Worker requests are signed with the shared secret and expire after five minutes. The system has no general shell tool. The runner accepts bounded text snapshots and executes only pytest inside a container. Tests can execute arbitrary Python within that container. Its workspace volume is writable and has no disk quota, so a hostile test can consume disk until the timeout. Use a dedicated Docker host for untrusted repositories.

## API and monitoring

The existing task routes remain available. `POST /api/v1/tasks` accepts optional `allowed_deletions` alongside `request` and `acceptance_criteria`. Use `/approve` and `/reject` for plan approval. After testing and review, the dashboard requires a user-supplied branch name. `POST /api/v1/tasks/{task_id}/deploy` accepts `branch` and the reviewed `snapshot_digest`. `POST /api/v1/tasks/{task_id}/reject-deployment` leaves the workspace untouched. Deployment reports include the branch, commit and GitHub URL.

The agent rejects protected paths and detected credentials, checks the reviewed snapshot, and verifies the Git index before committing. For an existing repository, modified and deleted files must match the task baseline on the remote default branch. An empty repository receives only approved files on the supplied branch. GitHub may make that first branch the default. Pushes use a create-only lease and never overwrite existing branches. If the push outcome is uncertain, inspect the reported commit on GitHub before taking further action.

Requests wait for the graph to reach its next interrupt or terminal state. Refreshing the task reads its last persisted checkpoint. The dashboard's Stop action permanently stops a task and signals the workers and test sandbox through Redis. An already-started commit cannot be stopped. Stop requires Redis to be reachable. Use `POST /api/v1/tasks/{task_id}/stop` to stop through the API.

Delete removes the task's history and PostgreSQL checkpoints using `DELETE /api/v1/tasks/{task_id}`. Stop active tasks before deleting them. The isolated workspace and deployment checkouts are retained on the task volume for manual recovery and cleanup. The browser workspace key is a local bearer capability and is unsuitable for public multi-user deployment.

## Tests

Run the backend suite from the backend directory.

```powershell
..\.venv\Scripts\python.exe -m pytest
```

For PostgreSQL integration tests, set `TEST_DATABASE_URL` to a disposable database. Task-control integration tests also require `TEST_REDIS_URL`. For real Docker sandbox tests, first build the pytest image, then set `RUN_DOCKER_TESTS=1`. The default suite uses deterministic model substitutes for unit and HTTP integration tests. To run the synthetic end-to-end test with the configured live provider, set `RUN_LIVE_LLM_TESTS=1`. This sends the synthetic task and files to the provider and may incur usage charges.
