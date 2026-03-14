# Bespoke Curator - Architecture Review

**Date:** 2026-03-14
**Scope:** Reliability, Durable Execution, and Batch Processing

---

## 1. Executive Summary

Bespoke Curator is a Python library for synthetic data generation and bulk LLM inference at scale. It supports 15+ LLM providers (OpenAI, Anthropic, Gemini, Mistral, LiteLLM) across three execution modes: **online** (real-time), **batch** (async 50% discount), and **offline** (local vLLM).

The architecture is well-designed with clear separation of concerns through a strategy/factory pattern. However, there are several reliability gaps in durable execution, batch processing, and error handling that could lead to data loss, silent failures, or unrecoverable states at scale. This review identifies **15 concrete issues** with actionable recommendations.

---

## 2. Architecture Overview

### 2.1 Core Data Flow

```
User Dataset
    → LLM.__call__()
        → Fingerprint & Cache Check
        → BaseRequestProcessor.run()
            → create_request_files()    → requests_N.jsonl + metadata_N.json
            → requests_to_responses()   → responses_N.jsonl (provider-specific)
            → create_dataset_files()    → {hash}.arrow
        → CuratorResponse
```

### 2.2 Key Abstractions

| Layer | Class | Responsibility |
|-------|-------|---------------|
| User API | `LLM` | Fingerprinting, caching, orchestration |
| Formatting | `PromptFormatter` | Prompt/response conversion, schema validation |
| Processing | `Base*RequestProcessor` | Provider-agnostic request lifecycle |
| Provider | `OpenAI/Anthropic/Gemini*Processor` | API-specific translation |
| Tracking | `*StatusTracker` | Progress, costs, rate limiting |
| Persistence | File-based JSONL + Arrow | Caching and durability |

### 2.3 Strengths

- **Clean strategy pattern**: Adding a new provider requires implementing ~6 abstract methods
- **Automatic provider detection**: Factory pattern determines processor from model name
- **Content-addressable caching**: Deterministic fingerprint from (dataset, prompt_func, model, response_format, params)
- **Structured output validation**: Pydantic models enforced end-to-end
- **Cost tracking**: Real-time cost projection with per-provider pricing

---

## 3. Reliability Issues

### ISSUE 1: Batch State Persistence Uses Non-Atomic Writes

**File:** `base_batch_request_processor.py:346-355`

```python
async def update_batch_objects_file(self):
    async with self._batch_objects_file_lock:
        with open(self.batch_objects_file, "w") as f:
            f.write(self.tracker.model_dump_json())
```

**Problem:** Writing directly to `batch_objects.jsonl` with `"w"` mode is not crash-safe. If the process is killed during the write (OOM, SIGKILL, power loss), the file will be truncated or partially written, making the entire batch run unrecoverable.

**Severity:** **Critical** — This is the single source of truth for batch state. Corruption here means all in-flight batches are lost (potentially thousands of dollars of API calls).

**Recommendation:** Use atomic write pattern:
```python
async def update_batch_objects_file(self):
    async with self._batch_objects_file_lock:
        temp_file = self.batch_objects_file + ".tmp"
        with open(temp_file, "w") as f:
            f.write(self.tracker.model_dump_json())
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_file, self.batch_objects_file)  # atomic on POSIX
```

---

### ISSUE 2: Response File Append Without fsync

**File:** `base_online_request_processor.py:625-626`

```python
async with aiofiles.open(filename, "a") as f:
    await f.write(json_string + "\n")
```

**Problem:** Responses are appended without any durability guarantee. A crash could lose the last N responses that are buffered in the OS page cache but not yet flushed to disk. With high-throughput online processing, this window could contain hundreds of responses.

**Severity:** **Medium** — Lost responses will be retried on resume, but the user loses time and incurs duplicate API costs.

**Recommendation:** Periodically flush to disk (e.g., every 100 responses or every 5 seconds) rather than after every write (which would hurt throughput).

---

### ISSUE 3: Race Condition in Online Response File Writes

**File:** `base_online_request_processor.py:625-626`

Multiple concurrent `handle_single_request_with_retries` tasks can call `append_generic_response` simultaneously. While `aiofiles.open` in append mode is generally safe on Linux (due to `O_APPEND` semantics), the `json_string + "\n"` write is **not guaranteed to be a single write syscall** — `aiofiles` may split it into multiple writes, leading to interleaved JSONL lines.

**Severity:** **Medium** — Corrupted response files cause data loss on resume.

**Recommendation:** Add a lock around response file writes:
```python
self._response_file_lock = asyncio.Lock()

async def append_generic_response(self, ...):
    async with self._response_file_lock:
        async with aiofiles.open(filename, "a") as f:
            await f.write(json_string + "\n")
```

---

### ISSUE 4: `total_cost` Mutation Bug in Batch Processing

**File:** `base_batch_request_processor.py:629-634`

```python
total_cost = 0.0
# ...
if generic_response.response_cost:
    total_cost += generic_response.response_cost
```

**Problem:** `total_cost` is a float (immutable), passed by value. The `+= ` inside `_process_single_response` modifies a local binding, not the caller's `total_cost`. The final `self.tracker.update_token_and_cost(total_token_usage, total_cost)` call at line 565 always passes `0.0` for cost.

Note: `total_token_usage` works correctly because `_TokenUsage` is a mutable object and its fields are mutated in-place.

**Severity:** **High** — Batch processing always reports $0.00 cost. Users cannot track spend.

**Recommendation:** Use a mutable container (list or dataclass) for `total_cost`, similar to how `total_token_usage` is handled:
```python
@dataclass
class _CostAccumulator:
    value: float = 0.0

total_cost = _CostAccumulator()
# In _process_single_response:
total_cost.value += generic_response.response_cost
```

---

### ISSUE 5: No Timeout on Batch Polling Loop

**File:** `base_batch_request_processor.py:765-785`

```python
while self.tracker.n_submitted_batches + self.tracker.n_finished_batches > 0:
    # ... poll, download, resubmit
    await asyncio.sleep(self.config.batch_check_interval)
```

**Problem:** This loop has no maximum duration. If a batch gets stuck in a non-terminal state on the provider side (which happens — OpenAI batches can hang indefinitely), this loop runs forever. The `completion_window` is "24h" by default but is never enforced client-side.

**Severity:** **Medium** — Processes hang indefinitely, blocking pipelines.

**Recommendation:** Add a configurable maximum wait time:
```python
max_wait = self.config.max_batch_wait_seconds or 86400  # 24h default
start = time.time()
while ...:
    if time.time() - start > max_wait:
        logger.error("Batch processing timed out")
        break
    ...
```

---

### ISSUE 6: Retry Logic Doesn't Handle Partial Batch Failures Correctly

**File:** `base_batch_request_processor.py:719-728`

```python
if batch.status == GenericBatchStatus.FINISHED.value:
    self.tracker.mark_as_finished(batch)
    if n_failed_requests > 0:
        await self._tag_batch_as_retry(batch)
```

When a batch has partial failures, the **entire batch** is tagged for resubmission. On resubmit, `submit_batch_from_request_file` filters out `completed_request_ids`, so only failed requests are resent. However:

1. The `completed_request_ids` are read from the response file (`validate_existing_response_file`), which strips failed responses.
2. But `generic_response_file_from_responses` opens the response file in **append mode** (`"a"`), so the new batch's successful responses are appended alongside the original batch's successful responses.
3. On the **next** resume, `validate_existing_response_file` may find duplicate `original_row_idx` entries.

**Severity:** **Medium** — Duplicate responses could silently appear in the output dataset.

**Recommendation:** Deduplicate by `original_row_idx` when reading response files back, or use a separate response file per retry attempt.

---

### ISSUE 7: Cache Fingerprint Excludes `parse_func`

**File:** `llm.py:154-162`

```python
fingerprint_str = "_".join([
    str(dataset_hash),
    str(prompt_func_hash),
    str(self.prompt_formatter.model_name),
    str(self.prompt_formatter.response_format...),
    str(self.batch_mode),
])
```

**Problem:** The `parse_func` is **not** included in the cache fingerprint for the working directory. It's only used later as `parse_func_hash` for the `.arrow` dataset file. This means if a user changes their `parse_func` (which transforms LLM responses into dataset rows), the **same cached LLM responses** are reused (correct), but the working directory is the same, so the old `responses_*.jsonl` files with `parsed_response_message` from the old `parse_func` are reused.

The `create_dataset_files` method re-processes responses anyway (line 470: `response.parsed_response_message = self._process_response(response)`), so this works in practice, but the `parsed_response_message` field in the JSONL is stale.

**Severity:** **Low** — Works correctly due to re-processing, but the stale `parsed_response_message` is confusing for debugging. This is a reasonable design choice: cache LLM responses, re-apply parse.

**Recommendation:** Document this behavior explicitly.

---

### ISSUE 8: No Idempotency Key for Batch Submissions

**Files:** `openai_batch_request_processor.py`, `anthropic_batch_request_processor.py`

When `submit_batch` is called, there's no idempotency mechanism. If the process crashes after the API accepts the batch but before `update_batch_objects_file()` persists the batch ID, the batch is "orphaned" — running on the provider but unknown to the tracker.

On resume, the same requests are resubmitted as a **new** batch, causing:
- Double API costs
- Potentially hitting batch quota limits

**Severity:** **High** — Financial impact at scale. A single crash during submission of 10 batches could double the cost.

**Recommendation:**
1. Use the request file path as an idempotency key in batch metadata
2. On startup, query the provider's batch list API to reconcile orphaned batches
3. OpenAI supports `metadata` on batch creation — store the request file hash there

---

### ISSUE 9: `require_all_responses` Deletes the Arrow File

**File:** `base_request_processor.py:505-507`

```python
if self.config.require_all_responses:
    os.remove(dataset_file)
    raise ValueError("Some requests failed and require_all_responses is True.")
```

**Problem:** When `require_all_responses=True` and some requests fail, the already-written Arrow dataset file (which contains all successful responses) is **deleted**. The user loses all successful results and must re-run the entire pipeline from scratch.

**Severity:** **High** — Destroys successful work. In a run of 1M requests where 1 fails, 999,999 successful responses are thrown away.

**Recommendation:** Don't delete the Arrow file. Instead, raise the error but leave the partial results available for the user to inspect or retry with `require_all_responses=False`:
```python
if self.config.require_all_responses:
    raise ValueError(
        f"Some requests failed and require_all_responses is True. "
        f"Partial results available at {dataset_file}. "
        f"Re-run with require_all_responses=False to use partial results."
    )
```

---

### ISSUE 10: Silent Data Loss When `parse_func` Raises

**File:** `base_request_processor.py:396-408`

```python
try:
    responses = self.prompt_formatter.parse_func(row, data.response_message)
except Exception as e:
    logger.warning(f"Skipping response due to error in `parse_func` :: {e}")
    return
```

**Problem:** When the user's `parse_func` raises an exception, the response is **silently dropped** with only a warning log. The raw LLM response (which may be perfectly valid) is lost from the output dataset. The user has no way to know which responses were dropped or to recover them.

This interacts badly with `require_all_responses=True` — the check at line 505 will detect missing responses, but by then the information about *why* they're missing is gone.

**Severity:** **Medium** — Silent data loss. A bug in `parse_func` could drop thousands of valid LLM responses.

**Recommendation:**
1. Count and report parse failures separately from API failures
2. Store the raw response in `failed_requests.jsonl` so users can reprocess
3. Consider a `strict_parse` mode that raises immediately

---

### ISSUE 11: File Descriptor Limit Set Unconditionally

**File:** `base_request_processor.py:50-53`

```python
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
desired_limit = min(10_000_000, hard)
resource.setrlimit(resource.RLIMIT_NOFILE, (desired_limit, hard))
```

**Problem:** This is called in `__init__`, meaning simply **importing and instantiating** an `LLM` object changes a process-wide resource limit. This is a side effect that could surprise users, especially in multi-tenant environments (e.g., Jupyter notebooks, web servers, Docker containers with ulimit restrictions).

**Severity:** **Low** — Unlikely to cause issues but violates principle of least surprise.

**Recommendation:** Move this to `run()` and only set it if needed. Consider logging when the limit is actually changed.

---

## 4. Batch Processing Architecture Review

### 4.1 Lifecycle State Machine

The batch lifecycle is managed through the `BatchStatusTracker` with these states:

```
unsubmitted_request_files → submitted_batches → finished_batches → downloaded_batches
                                    ↑                    |
                                    |                    ↓
                              to_resubmit_batches ←──(on failure)
```

**Assessment:** The state machine is sound, but transitions are not transactional. A crash between `mark_as_finished()` and `update_batch_objects_file()` loses the state transition.

### 4.2 Batch Splitting

```python
# Auto mode: dynamically calculate batch size based on content
batch_size = _get_optimal_batch_size(start_idx)

# Fixed mode: user-specified batch size
num_batches = ceil(len(dataset) / batch_size)
```

**Assessment:** The auto-splitting based on byte limits is well-implemented. It correctly handles the case where individual requests vary significantly in size (e.g., multimodal prompts).

### ISSUE 12: Batch Auto-Size Has No Lower Bound

**File:** `base_request_processor.py:263-278`

```python
def _get_optimal_batch_size(start_idx: int) -> int:
    batch_size = self.max_requests_per_batch
    # ...
    for idx, dataset_row in enumerate(current_dataset):
        if batch_size_bytes + request_size >= self.max_bytes_per_batch:
            batch_size = idx
            break
```

**Problem:** If the first request exceeds `max_bytes_per_batch`, `batch_size` is set to `0` (since `idx=0`), which could cause an infinite loop in the calling `while True` loop (line 286), as `start_idx` never advances.

**Severity:** **Medium** — Infinite loop on oversized requests.

**Recommendation:** Add a minimum batch size of 1:
```python
batch_size = max(1, idx)
```

---

### ISSUE 13: Batch Check Interval is Static

**File:** `base_batch_request_processor.py:784`

```python
await asyncio.sleep(self.config.batch_check_interval)  # default 60s
```

For small batches (e.g., 100 requests), checking every 60 seconds is reasonable. For large batches (1M+ requests) that take hours, this polling creates unnecessary API traffic and log noise.

**Severity:** **Low** — Wasted API calls and log spam.

**Recommendation:** Exponential backoff capped at a maximum:
```python
interval = min(self.config.batch_check_interval * (1.5 ** poll_count), 300)
```

---

## 5. Durable Execution Assessment

### 5.1 What Works Well

| Feature | Assessment |
|---------|-----------|
| Request file caching | Requests are materialized to JSONL before submission — survives restarts |
| Response file resumption | `validate_existing_response_file()` correctly filters valid responses on resume |
| Fingerprint-based dedup | Same (dataset, prompt, model) → same cache directory → automatic resume |
| Batch object persistence | `batch_objects.jsonl` enables batch state recovery (when not corrupted) |
| Metadata DB | SQLite tracks run history for the viewer, independent of cache |

### 5.2 What Doesn't Work Well

| Gap | Impact |
|-----|--------|
| No write-ahead log | State transitions are not crash-safe |
| No batch reconciliation | Orphaned batches on crash are not recovered |
| No checkpointing | Online mode processes all requests in one pass — no intermediate saves |
| No distributed locking | Multiple processes with same fingerprint can corrupt shared cache |
| No heartbeat/timeout | Hung batches block indefinitely |

### ISSUE 14: Online Mode Has No Checkpoint Mechanism

**File:** `base_online_request_processor.py:317-461`

The entire `process_requests_from_file` method runs as a single async pass. If the process is killed after processing 900,000 of 1,000,000 requests, `validate_existing_response_file` will recover the responses that were flushed to disk, but:

1. Responses buffered in aiofiles but not yet flushed are lost
2. The status tracker state is entirely in-memory and lost
3. Cost/token statistics must be recomputed from response files

**Severity:** **Medium** — Mostly recoverable but wastes time and money on duplicate API calls.

**Recommendation:** Add periodic checkpointing:
- Flush response files every N responses
- Persist status tracker snapshot periodically

---

### ISSUE 15: No Distributed Coordination

If two processes (or two Jupyter cells) invoke the same LLM pipeline with the same fingerprint simultaneously, they share the same working directory and can:
- Both write to the same request files
- Both append to the same response files
- Create a corrupted Arrow dataset

**Severity:** **Medium** — Likely in notebook environments where users re-run cells.

**Recommendation:** Use a lock file (`fcntl.flock` or `filelock` library) on the working directory.

---

## 6. Summary of Recommendations

### Critical Priority (Data Loss / Financial Risk)

| # | Issue | Fix |
|---|-------|-----|
| 1 | Non-atomic batch state writes | Use temp file + `os.replace()` pattern |
| 4 | `total_cost` mutation bug in batch processing | Use mutable accumulator |
| 8 | No idempotency for batch submissions | Store idempotency keys, reconcile on startup |
| 9 | `require_all_responses` deletes successful results | Keep partial results, raise with path info |

### High Priority (Reliability)

| # | Issue | Fix |
|---|-------|-----|
| 3 | Race condition in response file writes | Add asyncio.Lock |
| 5 | No timeout on batch polling | Add max_batch_wait_seconds config |
| 6 | Partial batch retry may create duplicates | Deduplicate by original_row_idx |
| 10 | Silent data loss on parse_func errors | Track separately, store raw responses |
| 12 | Auto batch size can be zero | Add `max(1, idx)` bound |
| 14 | Online mode has no checkpointing | Periodic flush + tracker snapshot |

### Low Priority (Quality of Life)

| # | Issue | Fix |
|---|-------|-----|
| 2 | No fsync on response append | Periodic flush |
| 7 | Cache fingerprint excludes parse_func | Document intentional behavior |
| 11 | File descriptor limit side effect | Move to run(), add logging |
| 13 | Static batch check interval | Exponential backoff |
| 15 | No distributed coordination | File locking on working directory |

---

## 7. Architecture Recommendations

### 7.1 Consider a Write-Ahead Log (WAL) for Batch Processing

The current approach of persisting `batch_objects.jsonl` as a single JSON blob is fragile. A WAL-based approach would:
1. Append state transitions as individual log entries
2. Reconstruct state by replaying the log
3. Survive partial writes (each entry is independently valid)

This is the same pattern used by databases (SQLite WAL mode) and workflow engines (Temporal, Airflow).

### 7.2 Add a Batch Reconciliation Step

On startup, before submitting new batches:
1. Query the provider's batch list API (e.g., `client.batches.list()` for OpenAI)
2. Match running batches to local state via metadata
3. Adopt orphaned batches into the tracker
4. Cancel truly abandoned batches (configurable)

### 7.3 Consider Separating Orchestration from Execution

The current architecture tightly couples orchestration (what to process) with execution (how to call the API). A cleaner separation would:
- Make it easier to add distributed execution (multiple workers)
- Enable better fault tolerance (orchestrator can reassign failed work)
- Allow different scaling strategies per provider

This is a longer-term architectural evolution, not an immediate need.

---

## 8. Conclusion

Bespoke Curator has a **solid foundational architecture** with clean abstractions and good extensibility. The strategy pattern for provider support and the content-addressable caching system are particularly well-designed.

The primary reliability gaps center around **crash safety of state persistence** (Issues 1, 8) and **error handling that discards valid work** (Issues 9, 10). These are the highest-impact items to address and would significantly improve the library's production readiness for large-scale (1M+ request) workloads where failures are expected, not exceptional.

The batch processing system is functionally correct but needs hardening around state transitions and crash recovery. The online processing system works well for the happy path but lacks checkpointing for long-running jobs.

Overall assessment: **Production-ready for moderate scale (~100K requests) with known limitations. Needs hardening for large-scale production use (1M+ requests).**
