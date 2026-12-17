# Assistance / Jarvis foundation review

Baseline: main `6b55ca7`. Review reconstructed from source and current GitHub state on 2026-12-17. No earlier audit document was present in the supplied workspace. Respect AGENTS.md: stabilize S4, reuse components, no System 5 or extra orchestration layers.

## Existing implementation

- Terminal: `main.py` owns initialization, chat, slash commands and shutdown. Its size and broad startup exception blocks couple otherwise independent capabilities.
- Reasoning: `s4_classifier`, `s4_roles`, `s4_dispatcher` select existing local model roles. The legacy `model_router`, `provider_manager`, `cloud_llm` support local and three cloud providers. These are separate paths, not one verified provider abstraction. Single-model mode already exists.
- Persistence: SQLite stores conversations, state, action logs and provider usage. Chroma provides embeddings/retrieval for memories and knowledge. S4 daily/weekly/profile JSON adds a third persistence mechanism.
- Actions: registered Python handlers cover local goals, habits, projects and memory. Intent extraction, confidence, risk, previews and safe mode exist. This is not permissioned OS automation. Execution now rechecks enabled/safe mode, risk, confidence, schema and explicit confirmation. This is an in-process guard for existing trusted local handlers, not a sandbox or authorization system for external services. Additional sensitive tools still require a reviewed permission boundary.
- Workflows: APScheduler, notification queue, daily/weekly review, focus sessions and research helpers exist. Live workflow success depends on local model services and initialized managers.
- Knowledge: explicit PDF/Markdown/text ingestion, chunking, Chroma collections and retrieval exist. Markdown support is not vault synchronization. There is no implemented Obsidian watcher, writeback or account connection.
- Interface: existing read-only dashboard shows academics, roadmap, focus and daily/weekly stats. This change serves it on one loopback origin, restricts Host/Origin, removes wildcard CORS, returns proper errors, and prevents note/exam descriptions being rendered as HTML.

## Findings and practical order

1. **Local access boundary (addressed in this branch):** prior API bound all interfaces, wildcard CORS, always returned 200 and exposed exception details. Now loopback only, fixed asset allowlist, no-store responses and generic errors. No authenticated remote dashboard is claimed.
2. **Boot reliability:** fresh runtime import of `main` failed at missing `rich`; requirements are unpinned. Eager Chroma/embedding imports precede degraded-mode handling. Reproduce in a disposable venv before claiming startup stability. Do not download model weights silently. Dashboard bind failure currently shares the fatal S4 initialization block.
3. **Cloud privacy and cost:** tracked YAML enables local-only mode, but hardcoded mode defaults differ. Offline filtering occurs in provider selection, while direct health/availability paths need matching guards. This branch blocks direct cloud completion/health/availability/status in local-only and offline modes, uses Anthropic model listing instead of generation, removes prompt/key-suffix debug logs and fixes incomplete cached response metadata. These checks use fixtures, not real cloud calls. Sensitive detection is keyword-based, not a privacy guarantee; retrieved history/notes also need policy treatment.
4. **Memory durability:** This branch replaces S4 JSON atomically and tests replacement/serialization failures and archive failure before reset. Lazy memory package exports allow S4 imports without ChromaDB. Load errors still degrade to empty state; serialized read-modify-write remains needed if multiple writers are retained. Clarify which store owns each fact before building synchronization. Do not modify tracked personal profile data during tests.
5. **Action correctness:** This branch validates confidence and parameter schema, rechecks enabled/safe mode and risky-action confirmation before handler invocation, preserves audit parameters against handler mutation and propagates execution failure to the CLI. Eleven tests use fixture tools only. High-risk undo is also blocked by safe mode; no silent bypass is retained. End-to-end undo still needs a dedicated workflow test. External side effects need explicit scopes, preview and confirmation at execution time.
6. **Retrieval:** chunk size is a word heuristic; oversized paragraphs can exceed it. This branch now bounds oversized paragraphs by source word count, validates overlap settings and keeps page/section metadata attached to the correct words. Four tests cover boundaries, overlap coverage and metadata. Token counts, deterministic re-ingestion and deletion tests remain before vault indexing.
7. **Dependencies:** unpinned SDKs, heavy embedding stack and older Gemini SDK complicate reproducibility. Produce a clean install and dependency audit before choosing compatible bounds; do not claim an audit from these HTTP tests.

## Roadmap with review gates

- **Foundation:** model-free CI, secure existing dashboard, local/offline policy tests, durable persistence and bounded ingestion. Then verify clean boot with models absent and present, daily review and weekly planning with deterministic fixtures.
- **Provider consolidation:** keep current S4 entry point; map current clients and fallback behavior. Review which path becomes authoritative before removing legacy code. Keep cloud disabled by default until per-request consent and context classification are defined. No live paid requests in this programme.
- **Second brain:** start with explicit read-only import of a user-selected Markdown folder through the current ingestion pipeline. Preserve vault-relative provenance and content hashes; exclude hidden files, secrets, attachments and symlinks by default. Decide deletion/reindex semantics and approved folders before implementing sync. No vault access has been enabled.
- **Local automation:** expand existing registry only after execution-time permission checks and tests. Start with dry-run, reversible local tasks. Shell execution, messaging, credentials and personal account access remain gated by explicit user approval.
- **Dashboard:** improve current screen's status/error states and accessibility; use the same API. Remote access/authentication, voice and new UI frameworks are deferred.

## Decisions for owner review

- Authoritative routing path and default model/provider; no assumption about available hardware or VRAM.
- Authoritative memory store, retention and treatment of already tracked profile files (public repository). No history rewriting authorized.
- Whether any cloud provider may receive personal history and retrieved notes, and under which explicit consent policy.
- Future Obsidian import folders and conflict/deletion policy; read-only import first is proposed.
- Whether remote dashboard access is necessary; it needs authentication design before exposure.

## Evidence limits

The new deterministic tests exercise real local HTTP behavior with fixture managers. Full CLI boot, embeddings, local inference, paid providers, live research, end-to-end daily/weekly workflows and personal data recovery have not passed by implication. Run them separately in an isolated environment and record the exact outcome.

## Additional scheduled-workflow verification

The scheduler called missing `DatabaseManager.backup`, `execute_write`, and `AnalyticsManager.update_habit_streaks` methods. Its SQL also used `failed`, a status forbidden by the goal schema. This branch adds a real SQLite backup using the SQLite API, including committed WAL data, and changes daily status to the existing derived overdue/habit analytics. Tests verify snapshot integrity, independence from later writes and preservation of active overdue goals. Private snapshots are ignored by Git. This is not a cross-store backup; the separate unused `BackupManager` ZIP helper still has stale settings references and must not be treated as a recovery solution.

## Verified boot checkpoint

The complete requirements installed into a local Python 3.12 CPU environment using `uv pip install --torch-backend cpu -r requirements.txt`. Full CLI import succeeded. An isolated local clone at `9cf8b51`, with local-only/offline mode, disabled scheduler and one-second local-provider timeouts, initialized SQLite, Chroma, knowledge, state and the dashboard, reached the prompt and exited via `/quit` with unavailable local models reported. Original data and configuration were not modified. This establishes absent-model boot, not working inference, embeddings retrieval quality or live daily/weekly generation. Dependencies remain unpinned and the older Gemini SDK needs migration review.

The absent-model run revealed redundant role health calls. Reports now fetch one fresh model list per provider per report and refresh on the next report; startup role resolution also shares each provider list. Three fixture tests cover probe counts, model unload and connection failures.

## Action testing boundary

Action package registration now defers the Ollama client and heavy memory imports until they are needed. All 39 foundation tests pass in a fresh venv containing only `requirements-foundation.txt`, as well as in the full CPU application environment. Confirmation is provided only after the CLI confirmation/preview response; it is not a credential and cannot isolate hostile Python code. No shell/account/message tools have been added.
