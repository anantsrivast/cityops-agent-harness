# cityops-agent-harness

A 4-notebook series (package `cityops_harness`) teaching agent memory + harness
engineering — the sequel to the CityOps Copilot workshop. The original workshop
notebook `notebook_complete_ollama.ipynb` must stay untouched.

## Series and build order

foundation → 01 self-improving copilot → 02 curated long-term memory → 03 context
engineering → 04 evals.

- Design spec: `docs/superpowers/specs/2026-07-21-cityops-agent-harness-design.md`
- Phase plans: `docs/superpowers/plans/` (one per phase). Their checkboxes were
  never ticked during the build — treat each plan as the *intended* design, and
  the git history plus the status block below as the progress record. The open
  gap list lives in `docs/WALKTHROUGH.md` §7.

Status at last update (2026-11-30): **the whole series (foundation + notebooks
00–04) is built**; notebooks 03 and 04 are owed live passes (below).
Phase 04 (evals) runs its five evals as Langfuse datasets with scored traces via
the Experiments API; the local Langfuse stack must be up (see below).

Notebook 03 was rewritten 2026-10-21/22: the hand-rolled `HARNESS_CARD`
compaction and the strength-based card (old §4b) are gone. It posts a 96-turn
season (7 planted facts: 3 loud, 3 quiet, 1 verbatim; drift; decoys) into
notebook 02's store under user `inspection-season`, probes the store's running
summary / retrieved memories / context card, and falls back to memory search,
then the verbatim transcript. 2026-11-30 followed through: the card helpers
(`render_card`, `merge_card`, `fact_strength`, `select_for_eviction`,
`fact_status`, `card_fidelity`, `compaction_due`) were deleted from `context.py`,
which now holds only the offload helpers; nb04 evals 4 and 5 were ported to read
nb03's season thread (nb04 now `require`s 03) - eval 4 scores the card alone
(loud facts must survive) and card + tiered fallback (all 7 must be recovered);
eval 5 compares card / tiered / transcript / stateless, and its check is tiered
cheaper per correct than transcript. Those pass bars are **uncalibrated** - set
from the design, not a live run. `run_eval` now archives Langfuse dataset items a
previous version created and clears the eval's `HARNESS_EVAL` rows first.

Live-verification currency, which drifts as notebooks change: **nb03 has not run
live since its rewrite** (last pass 2026-10-08, on the old design); nb01
**2026-10-19: 0 cell errors, 30 green checks** (`LANGFUSE_MODE=off`), nb02
**2026-10-19 (final, with the §2 clean-slate reset): 0 cell errors, 32 green
checks** (`LANGFUSE_MODE=off`, 37 cells); nb00 2026-07-25 (its Langfuse check was
fixed 2026-11-30 - `auth_check()`, grey *skipped* when off - and has not run
since). **nb04 has not had a full live pass since 2026-07-24**; evals 4 and 5 are
new code, and the eval 3/5 fixes of 2026-10-08 were verified only offline.
Exception: eval 1 was rewritten 2026-10-19 to grade nb02's real gate (the SDK's
extraction under the shared `promote.CURATION_INSTRUCTIONS`, in sandbox user
`_eval_promotion`) and passed live through Langfuse: precision 1.00, recall 1.00,
every kept note one verbatim memory. Run order for the owed passes: nb03 first
(nb04 reads its season thread), then nb04 with the Langfuse stack up.

Remaining work is tracked in `docs/WALKTHROUGH.md` §7: no open gaps besides the
owed live passes; the deferred `tools_sha` skill-freshness redesign and its
notebook-04 stale-skill eval stay deferred (decided 2026-11-30).

Assertion design is its own failure mode, twice now: notebook 03 §5 failed live
on a *lexical sort over four tied finding_ids* while the mechanism under test
(fetch the blob, read the payload) worked perfectly, and notebook 04's evals 3
and 5 could pass vacuously or crash on the exact cases they existed to catch.
Keep an assertion on the mechanism it names - a check that fails for an unrelated
sub-skill, or cannot fail at all, measures nothing.

Notebook 02 has **no scheduling at all** (decided 2026-10-19: orchestration is not
memory). The promotion queue, the hourly stage job and the in-database briefing job
are gone; §4 promotes this run's notes with direct `promote_note` calls, and §6 builds
the briefing from current memory through the SDK and saves it under `/briefings/`.
§0 drops any leftover `HARNESS_STAGE_JOB` / `HARNESS_BRIEFING_JOB`, their procedures,
`HARNESS_PROMOTION_QUEUE` and `HARNESS_BRIEFING`, and needs only `CREATE TRIGGER`.
nb02 §2 resets state every run (decided 2026-10-19): it deletes every `CITY` memory
with `source_path` metadata, across all users, and empties `HARNESS_SCRATCH` - the
old `harbor_bridge` / pier-7 leftovers were polluting recall and the briefing.
Inbox threads and their raw messages are left; recall filters them by record type.
The copilot-as-producer section (nb01 §8b, moved to nb02 §2b on 2026-10-19) was
deleted the same day: a live agent loop that the memory mechanics never depended on.
The file keeps the `02_scheduled_briefings` name so registry keys and nb03/nb04's
`require`/`verify` calls are unchanged; the title is "Curated long-term memory".

All work is on `main`; the `foundation` branch is history.

## Key decisions (do not re-litigate)

- OCI Autonomous DB 23ai Always Free; in-DB ONNX embeddings. `EMBED_MODEL` stays
  `ALL_MINILM_L12_V2` — cross-notebook state checks in `cityops_harness/state.py`
  reference it statically.
- All three LLM providers first-class (Ollama / Anthropic / OpenAI) via one
  factory in `cityops_harness/llm.py`.
- Langfuse supports cloud and self-hosted (local) modes; `LANGFUSE_MODE=off` is valid.
- Each notebook is authored as `*_complete.ipynb`; learner `*_todo.ipynb`
  versions are generated by `tools/make_*_notebook.py`-style generators.
- Implementation closes the promotion gaps in `memory_promotion_review.md`
  (curation gate, verified success, skill lifecycle, provenance/supersession);
  the 5 Langfuse evals in notebook 04 target that review's "silent on" column.
- Notebook 01 retrieves *skills* by embedding distance (live-calibrated
  `SKILL_DISTANCE_MAX=0.65`) but **not tools**: tool retrieval by distance
  (`TOOL_DISTANCE_MAX=0.92`) was replaced 2026-08-11 by progressive disclosure —
  a hot core plus capability groups behind an `open_capability` meta-tool. A
  distance floor failed silently; an explicit request is a visible step.
- `oracleagentmemory>=26.8,<27` (2026-10-08). 26.8 is the floor for graph
  memory - `link_records` / `update_record_link` / `delete_record_link`, link
  traversal at search time (`num_hops`, `max_linked_results`) and
  `include_invalid_results`; notebook 02 is built on it end to end (see the
  next entry). Still capped below 27, where `table_name_prefix` is removed and
  nb02 reads `CITY_MEMORY` by that prefix. Floor also forces
  `litellm>=1.95.1` and (transitively) `cryptography>=50`.
- **Notebook 02 delegates curation and supersession to the SDK (decided
  2026-10-19, replacing the hand-rolled triage LLM, supersession LLM and the
  `HARNESS_MEMORY_META` sidecar).** Each `/inbox` note is posted as a message to
  its asset's thread; `MemoryExtractionConfig` with
  `memory_extraction_custom_instructions` is the gate (keep -> one memory, or
  nothing; no `hold`), link extraction writes `supersedes`, and
  `memory_extraction_inherit_message_metadata` carries `source_path` / `revision`
  / `days_ago` onto the memory. Established live in prototypes that day:
  - The SDK's built-in extraction prompt demands *atomic* facts (6 notes -> 21
    paraphrased facts by default). Our instructions are appended to it, and an
    explicit "OVERRIDE ... exactly one record, record_type memory, verbatim"
    held 7/7. §4 asserts one-memory-per-note and exact equality - keep that
    check; it is the guard against an SDK prompt change.
  - The link step can rewrite the *new* memory into a consolidated text that
    repeats the old one (`updated_source_memory_text`); LINK_INSTRUCTIONS forbids it.
  - Search returns raw `MessageRecord`s by default, and messages are never
    invalidated - recall must pass `record_types=["memory"]` (`["fact"]` is the
    SDK default type and matches nothing here).
  - A re-posted note becomes a new *valid* memory with no link, so promotion
    deletes memories by `source_path` first. Do not swallow `delete_memory`
    errors: that is how the old sidecar and the store drifted apart.
  - Invalidating relations are `supersedes`, `refines`, `duplicates` (the
    `CITY_MEMORY_LINK_DELETE_TRG` trigger and a direct test agree);
    `contradicts` / `supports` leave both memories valid.
  - Nothing in nb02 reads `CITY_MEMORY` in SQL any more; the briefing uses
    `list_memories` and filters to `valid` + `source_path`.
  - Do not write a §5c that *creates* the supersedes link before checking -
    a conflicting relation raises `ValueError: A conflicting memory relation
    already exists.`
- API shapes worth not re-deriving: `search(num_hops=1)` attaches
  `linked_results` as a `list[tuple[RecordRelation, SearchResult]]` where the
  result is the *neighbour* endpoint in whichever direction the relation was
  stored; `SearchResult.status` is a `RecordStatus` enum (`.value` is
  'valid'/'invalid'). v13 drops the per-store
  `<PREFIX>ORACLEAGENTMEMORY_SCHEMA_META` table (stores are registered
  centrally) and adds `<PREFIX>DOCUMENT` and `<PREFIX>THREAD_SUMMARY`.
- Naming: professional/descriptive names, not whimsical.

## Environment

- Local dev: `uv`-managed Python 3.12 venv at `.venv/`.
- Secrets come from `.env` locally (git-ignored) and from Codespaces secrets in
  a Codespace: WALLET_B64, DB_USER, DB_PASSWORD, WALLET_PASSWORD,
  ANTHROPIC_API_KEY. Never commit credentials.
- DB wallet lives in git-ignored `wallet/` (locally, decoded from WALLET_B64 in
  Codespaces by post-create).
- One-time DB grant already applied: `GRANT EXECUTE ON DBMS_CLOUD TO ANANT`
  (run as ADMIN; documented in README).

## Known carry-overs / untested

- **Strength-based card consolidation: REMOVED** (2026-11-30). Built 2026-07-25 as
  notebook 03 §4b; nb03's rewrite onto the store's own summary and context card
  dropped it, and its `context.py` helpers and tests were deleted. The design
  write-up remains in the spec; git history has the code.
- **RESOLVED 2026-10-08: `GRANT CREATE TRIGGER TO ANANT` is in place**, and the
  `CITY_` store now runs at schema v13 with `CITY_MEMORY_LINK` +
  `CITY_MEMORY_LINK_DELETE_TRG`. Getting there cost two failed runs and is worth
  not repeating: **never upgrade an existing store in place - recreate it.** The
  first attempt failed on the missing grant; the second, with the grant, failed
  on `ORA-00054` (exclusive DDL lock, no wait) from one stray session, and left
  the store stamped v12 carrying a v13 `MESSAGE.CONTENT JSON` column - readable
  by neither SDK version. §0's privilege gate cannot prevent the lock variant.
  The SDK then judged that state unupgradeable and rebuilt the schema clean,
  which is the path to take deliberately. Cost of a recreate: promoted memories
  replay from `HARNESS_SCRATCH`, but the prerequisite workshop's `CITY_THREAD`
  rows do not - re-run `notebook_complete_ollama.ipynb` for those. Learners are
  unaffected: a new store is created at v13 directly.
- Why that grant is needed at all: v13's `<PREFIX>MEMORY_LINK_DELETE_TRG`
  revalidates a memory when an invalidating relation is deleted. Without
  CREATE TRIGGER *every* 26.8 store open fails `ORA-01031` - fresh creates and
  upgrades alike, and `REQUIRE_EXISTING` too (it demands v13) - so nb02 cannot
  run at all. §0 checks CREATE TRIGGER (nb02's only grant now) and
  raises before the store is opened, so a missing grant is a red check rather
  than a half-migrated store. It cannot guard the `ORA-00054` lock variant.
- The ADB caps concurrent sessions at **30** (Developer tier). `get_connection`
  pools at 2 per process; exhaustion surfaces as `ORA-12506`/`DPY-6000`, which
  reads like the database is down even though the console shows it Available.
- `langfuse` needs the `langchain` meta-package importable, not just
  `langchain-core` — declared in `pyproject.toml`.
- Langfuse live score delivery **VERIFIED** (2026-07-24): local compose stack up,
  langfuse **4.14.1** (OTEL-based). Dataset+score linkage uses the **Experiments
  API** — `dataset.run_experiment(name=, task=, evaluators=[Evaluation(...)])`;
  the older `item.run()` / `start_as_current_span` idioms do NOT exist in 4.x.
  Compose fix applied: ClickHouse host ports remapped 9000→19000, 8123→18123 in
  `docker-compose.langfuse.yml` (9000 collides with minio and stray Jupyter ZMQ
  ports on a shared host); internal networking unaffected.
- Notebooks 00–03 stay green with `LANGFUSE_MODE=off`. **Notebook 04 (evals)
  requires Langfuse** (`LANGFUSE_MODE=local` + the stack up) by design — the spec
  mandates datasets with scored traces. Stop the stack with
  `docker compose -f docker-compose.langfuse.yml -f docker-compose.langfuse.override.yml down`.
- Codespaces boot validation in progress (recovery-mode causes fixed:
  moby:false, dropped ollama devcontainer feature).
- Confirm the Ollama `qwen3` tag supports tool calling.
- Consider parameterizing `state.REGISTRY` vs static EMBED_MODEL.
- Langfuse compose images pinned 2026-11-30: ClickHouse `25.8.33.6` (LTS line),
  MinIO by digest (Chainguard's free images publish only `:latest`). The pinned
  stack has not been brought up yet; the nb04 live pass is its first run.
- NEXTAUTH_URL port-forward README note (not done).
