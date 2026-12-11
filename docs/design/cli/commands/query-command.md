# `lmcache query` CLI Command Design

**Status:** Implemented lookup mode  |  **Updated:** 2026-12-12

## Goal
Provide single-shot engine requests, coordinator reads and prompt cache-coverage
lookups through the shared CLI metrics framework.
 

---

## Design Principles

### Single-shot, metrics-first command

`lmcache query` performs one logical query and reports result metrics
through the shared metrics framework (`BaseCommand.create_metrics()`), so users
can choose `--format terminal` or `--format json`.

### Three targets with one verb

`query` has three second-level targets:

- `query engine`: run one inference request and measure TTFT/TPOT/throughput.
- `query coordinator`: read one of the coordinator's HTTP APIs.
- `query kvcache`: inspect cache coverage for one prompt (lookup).
 
### Script-friendly output and behavior

- `--format json` produces machine-readable metrics.
- `--output` writes the same formatted result to file.
- Exit codes: `0` success, `1` runtime error, `2` argument/auth configuration error.
- Errors go to stderr, metrics go to stdout.

### Prompt corpora support

Engine and KV-cache queries accept `{name}` prompt templates through the shared
`PromptBuilder`, including the bundled `{lmcache}` document and custom files.

---

## Command Overview

```text
lmcache query
├── engine    # Single inference query with latency/token metrics
├── coordinator # Read a coordinator HTTP API
└── kvcache   # Single prompt cache-coverage lookup
```

```bash
$ lmcache query -h
usage: lmcache query [-h] {engine,coordinator,kvcache} ...

Run one query and report metrics.

subcommands:
  engine      Run one inference request and report TTFT/TPOT metrics
  coordinator Query the MP coordinator's read-only HTTP APIs
  kvcache     Look up prompt cache coverage on the MP coordinator
```

---

## Commands in Detail

### `query engine`

Send one inference request to an engine HTTP endpoint and report token/latency metrics; ``--prompt`` supports placeholders, where ``{lmcache}`` loads ``lmcache/cli/documents/lmcache.txt`` and custom documents use ``--documents NAME=PATH``.
 

```bash
# Single inference query
$ lmcache query engine --url http://localhost:8000/v1 \
     --prompt "{lmcache} Summarize LMCache usage." \
     --format terminal \
     --max-tokens 128
   
================= Query Engine =================
Model:                         facebook/opt-125m
Prompt documents lmcache:                    608
Prompt query:                                  9
--------------- Latency Metrics ----------------
Input tokens:                             618.00
Output tokens:                              9.00
TTFT (ms):                                 26.88
TPOT (ms/token):                            0.91
Total latency (ms):                        35.05
Throughput (tokens/s):                   1100.64
================================================
```

#### Proposed flags besides native engine query flags

| Flag | Description |
|------|-------------|
| `--url` | Engine HTTP endpoint (`http://host:port`) |
| `--prompt` | Prompt text, supports `{documents}` templates |
| `--timeout` | Request timeout in seconds (default: 30) |
| `--documents name=path` | Register custom documents template |



#### Output metrics
 
- `prompt_tokens`, `output_tokens`, `model`
- `ttft_ms`, `tpot_ms_per_token`, `total_latency_ms`, `throughput_tokens_per_s`

`output_tokens` uses the server's `completion_tokens` when present, including
zero. The request's `max_tokens` is used only when the count is absent.

### `query kvcache`

Lookup mode expands the raw prompt, tokenizes it, then sends one authenticated
JSON `POST /directory/lookup` to the MP coordinator with timeout 10 seconds.
The default base URL is `http://127.0.0.1:9300`; `normalize_url` adds a missing
HTTP scheme and removes trailing slashes. Store/retrieve round-trips and
per-chunk detail are out of scope.
 
```bash
# Lookup mode
$ lmcache query kvcache --url http://127.0.0.1:9300 \
    --prompt "{ctx} What is the example usage of lmcache?" \
    --documents ctx=context.txt \
    --model meta-llama/Llama-3.1-8B-Instruct
```
 

#### Flags

| Flag | Description |
|------|-------------|
| `--url` | Coordinator base URL (default `http://127.0.0.1:9300`) |
| `--prompt` | Required raw prompt for tokenization and lookup |
| `--model` | Required model/tokenizer ID or local tokenizer path |
| `--documents NAME=PATH ...` | Expand document placeholders; repeatable with multiple values |
| `--world-size` | Positive stored-request world size (default 1) |
| `--cache-salt` | Exact stored-request salt (default empty string) |
| `--api-key-file` | API key file overriding `LMCACHE_API_KEY` / `LMCACHE_API_KEY_FILE` |
| `--format` | `terminal` (default) or `json` |
| `--output` | Write the same formatted report to a file |
| `-q` / `--quiet` | Suppress stdout, not file output |

#### Tokenizer and request identity

Reuse the bench helper `try_load_tokenizer` only during execution so discovery
and help remain dependency-light. The optional `transformers` package must be
available; an unloadable tokenizer fails with a diagnostic naming the model
and the valid-model/local-path remedy. Encode the expanded prompt with
`add_special_tokens=True`; apply no chat template. Reject empty token sequences
before HTTP.

Send exactly `token_ids`, `model_name`, `world_size`, and `cache_salt`. Preserve
the entire ordered token sequence and exact salt, including an empty string or
literal `_default`, without truncation or sentinel conversion. The caller must
match storage's raw prompt, model/tokenizer, special token convention, world
size, salt and untagged namespace (empty tags). An engine chat template is not
reconstructed here.

#### Output metrics (lookup mode)

- `model`, `prompt_tokens`
- `cached_chunks_hit`
- `cached_chunks_total`
- `cached_chunk_location`
- `cached_tokens_hit`
- `cached_tokens_total`
- `cache_status` (`HIT`, `PARTIAL`, `MISS`)

The report title is `Query KV Cache`. JSON preserves numeric counts and maps.
For a 10-token prompt, two complete chunks, a reusable first 4-token chunk with
copies in two compartments and an unplaced second chunk, the metrics are:

```json
{
  "title": "Query KV Cache",
  "metrics": {
    "model": "m",
    "prompt_tokens": 10,
    "cached_chunks_hit": 1,
    "cached_chunks_total": 2,
    "cached_tokens_hit": 4,
    "cached_tokens_total": 10,
    "cached_chunk_location": {"l1/dram": 1, "l2/fs": 1},
    "cache_status": "PARTIAL"
  }
}
```

#### Aggregation and limitations

The pure `summarize_lookup(prompt_tokens, body)` groups rows by
`key.chunk_hash_hex` in first-occurrence response order, never hash sort order.
A hash qualifies only when every returned row has at least one placement,
including each rank and object-group row. Hashes are prefix-chained, so select
only the leading qualifying run, stopping before the first incomplete chunk.
Later placed chunks cannot contribute. This reusable-prefix estimate differs
from the coordinator's unchanged any-placement telemetry.

Count each prefix hash once in `cached_chunks_hit`; rank, object-group, owner
and replica copies cannot multiply it. `cached_chunks_total` remains the full
response distinct-hash count. Union each prefix hash's placement labels and
count it once per tier/backend in the sorted `cached_chunk_location` map.
Rows may use different locations; no common location is required, and location
counts can overlap.

Sum nonempty token metadata lengths once per prefix hash, using any row's
metadata for that hash. If any hash in the prefix lacks metadata on all rows,
`cached_tokens_hit` is unknown (`null` in JSON, `N/A` in terminal).
Unknown suffix metadata after a gap cannot affect the reported prefix count.
An empty prefix gives zero tokens and no locations. All reported hit counts,
tokens and locations are prefix-only.
`cached_tokens_total` is the full encoded prompt count, not inferred chunk size.

Status is MISS for an empty prefix, including zero complete chunks; HIT for a
nonempty prefix spanning every response chunk; PARTIAL otherwise. Unknown
prefix tokens do not change status. Trailing tokens in an incomplete suffix
are not looked up, even on HIT.

With two 256-token chunks and a 512-token prompt:

| Returned placements | Status | Cached chunks | Cached tokens |
|---|---|---|---|
| TP=2: first chunk on both ranks; second on rank 0 only | PARTIAL | 1/2 | 256 |
| TP=1: first chunk unplaced; second placed | MISS | 0/2 | 0 |
| TP=1: both chunks placed | HIT | 2/2 | 512 |

These are eventually consistent, advisory directory hints: placements and
metadata are read separately. Completeness covers only returned rows, not
absent or unreported object groups. It does not certify an atomic snapshot,
live availability or successful serving/retrieval.

Validate consumed fields only: object body, integer chunks in
`0..prompt_tokens`, result/key objects, nonempty string hashes and placement
tier/backend, integer token-ID lists. Reject boolean counts/IDs, inconsistent
nonempty lengths per hash, distinct-hash totals differing from chunks and
known placed-token sums exceeding prompt length (even with other unknown
metadata). Validate the whole reply before selecting the prefix: this bound
sums each hash with any placement once, including partial chunks and hashes
after a gap, rather than only the reported prefix. Malformed suffix rows and
inconsistent suffix lengths must still fail. Empty metadata and unrelated wire
fields are valid; no unreported ranks/groups or lengths are inferred. Invalid
replies raise `ValueError`, never an empty success report.


---

## API Surface and Dependencies

### `query engine`

Uses inference engine HTTP APIs (OpenAI-compatible or engine-native endpoint),
then computes CLI-side metrics from the single response stream/non-stream result.

No new dependencies required: use stdlib `urllib.request` and existing helpers.

### `query kvcache`

Lookup uses the MP coordinator only. Reuse
`quota._helpers.http_request("POST", ..., timeout=10,
headers=lmcache_auth_headers(args))`; do not import server schemas, native
extensions or accelerator modules, or change shared HTTP/tokenizer helpers.
 

---

## Implementation

- **`QueryCommand`** (`CompositeCommand` subclass) discovers second-level
  commands in `lmcache/cli/commands/query/`.
- **`query engine`:** `PromptBuilder` (`query/_prompt.py`) expands `{name}`
  placeholders from `--documents`; top-level metrics include model plus per-slot
  token estimates (e.g. prompt documents, prompt query). `Request`
  (`query/_request.py`) streams an OpenAI-compatible `/v1/chat/completions`
  or `/v1/completions` request; **Latency Metrics** repeats server usage (labeled
  **Input tokens**, not a duplicate client-side total).
- **`query kvcache`:** `KVCacheCommand` owns arguments, prompt expansion,
  execution-time tokenizer loading, HTTP and shared metrics emission.
  `query/_kvcache.py` validates and aggregates into a frozen `LookupSummary`.
- **Lookup errors:** missing flags or invalid world size exit `2` before
  tokenization/HTTP. Authentication configuration retains exit `2` and HTTP
  401 retains the shared API-key hint. Prompt/document, tokenizer, connection,
  timeout, HTTP, decoding and invalid-reply failures exit `1` with stderr
  diagnostics, no metrics and no result file.
- **Validation:** CPU-only CLI acceptance and summary differential tests mock
  the optional tokenizer and HTTP; no real server, torch or native extension
  is needed. Existing engine/coordinator tests remain unchanged.

---

## Phasing

| Phase | Work |
|-------|------|
| **1a** | `query engine` with prompt, max-tokens, TTFT/TPOT/throughput metrics |
| **1b (implemented)** | `query kvcache` lookup mode (prompt tokenization + cache coverage) |
| **future** | richer query diagnostics (per-chunk detail) |

