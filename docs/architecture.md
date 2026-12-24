# Architecture

This page describes the default Phase 2 workflow. The opt-in execution services, security boundaries and approval flow are documented in [Phase 3 execution](phase3.md).

## Request flow

The React dashboard calls FastAPI through the Vite or Nginx proxy. FastAPI derives a workspace identity from the supplied capability key and uses it to look up the task's private thread. PostgreSQL stores the task index and LangGraph checkpoints. Redis remains available for future session coordination and the optional Langfuse stack.

LangGraph runs a typed state machine. The assessment node asks the configured LangChain model whether the request has sufficient scope and acceptance criteria. Missing information triggers an interrupt. A chat response resumes the same thread and reassesses it, up to the configured clarification limit.

The planning node requests a validated plan with steps and expected outcomes. An approval interrupt then saves the pending state. Approving resumes the graph and calls the Development Agent. Rejecting ends the graph. A PostgreSQL advisory lock prevents simultaneous resumes of the same task.

## A2A boundary

The Development Agent runs as a separate ASGI service. It publishes its card at `/.well-known/agent-card.json`. The orchestrator discovers the card with the official A2A Python SDK and sends a JSON data part through the SDK's JSON-RPC client. The agent returns a typed artifact through the A2A task lifecycle. The client accepts only a completed result matching the task ID.

The agent uses its own model configuration and returns a proposed approach, likely affected areas, risks and verification ideas. It has no repository access, code runner or deployment tools. Its A2A task store is process-local. The orchestration checkpoint and returned result are durable in PostgreSQL.

## Safety and limitations

Task content is passed to the model as untrusted data. Model output is validated against schemas. The graph permits only the analysis call after an explicit approval. There are no tools that modify repositories or deploy software.

The workspace key is a local bearer capability. It isolates task records by possession of a random key and requires replacement with authenticated identities and authorization for a multi-user deployment. The A2A service is intended for the trusted local network. Add service authentication before exposing it externally.

Model calls and A2A requests are synchronous from the HTTP caller's perspective. Durable background jobs, cancellation, retry recovery after a process crash during a call, and production observability remain future work.
