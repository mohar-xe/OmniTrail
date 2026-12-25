# OmniTrail — Project Plan

> Status: draft v0.1 (2026-12-25). Living document — revise as decisions land.
> Tagline: *Traceable multimodal retrieval — pick the trail, not the tale.*
> Planning only for now; no implementation is implied by this file.

## 1. Goal & non-goals

**Goal.** Build a **retrieval-only** multimodal RAG system (text, images, speech) with:

- a single compact encoder (OmniDeBERTa family) in one shared embedding space
- production-grade, traceable storage (vectors + provenance + retrieval traces + graph index)
- an evaluation harness that measures retrieval against gold contexts
- a **zero-cost, no-credit-card** deployment path
- an optional **graph-based retrieval branch** based on minimal AMR triplets / WWLK-P

**Non-goals.**

- No LLM generation in the loop. The "answer" is the retrieved context plus provenance.
- No paid infrastructure, no credit-card-gated services.
- No OCR/visual-document retrieval in v1 (see encoder limitation below).
- No training or fine-tuning of the encoder in v1.

## 2. Why this shape

The task is framed as: for an input `x` there is a gold context `y`; the system returns
`y` (and its source) rather than generating text. Generation is expensive and hard to
audit; retrieval is cheap, deterministic, and directly measurable with standard IR
metrics, and every result can be traced back to a source record.

## 3. Encoder choice & constraints

Primary encoder: **OmniDeBERTa** (Knowledgator, arXiv 2612.11176, Apache-2.0).

| Property | Value |
|---|---|
| Embedding | 768-d, L2-normalized, read at `[EMBED]` token, one shared space for text/image/audio |
| Models | `OmniDeBERTa-300M-A115M-Embedder`, `-170M-A60M-`, `-100M-A30M-` (plus Base/Discriminator) |
| Text | English, DeBERTa-v3 tokenizer, up to 8192 tokens; retrieval prompts (`query`, `document`) |
| Images | 256x256, 256 patches of 16x16, no prompt |
| Audio | English speech, 16 kHz mono, log-mel, clips up to 60 s |
| Mixed inputs | text + images + clips in one sequence |
| Edge/ONNX | fp32/fp16/int8 SmoothQuant ONNX graphs; 100M int8 ≈ 75–96 MB per modality graph |
| Vector space | Shared with EmbeddingGemma-2 teacher; all OmniDeBERTa embedders mutually comparable |

Reference numbers (model cards):

- Text: MTEB(eng, v2) 66.3 (300M), 65.3 (100M).
- Images: MIEB(lite) English non-OCR; Flickr30k R@1 image→text 89.6 / text→image 76.8 (300M).
- Speech: MAEB(v1) English speech retrieval 86.1 (300M), 85.0 (100M).

**Hard limitations that drive benchmark selection:**

- English only (text and speech).
- Images read at 256x256; **cannot read text in images**; documents/screenshots out of scope.
- Audio up to 60 s; speech-only (no music/environmental sound).
- Therefore **ViDoRe v2 / VisDoc / DocVQA-style visual-document retrieval are out of
  scope** for this encoder (deferred track with a pluggable doc-capable encoder or OCR).
- MMEB-V2 video tasks are unsupported (deferred).

**Size profiles.**

- Public free API: `100M-A30M` int8 ONNX (fits 512 MB RAM).
- Offline benchmark runs / full quality: `300M-A115M` (local or free GPU notebook).
  Same vector space, so numbers are comparable across profiles.

## 4. Benchmark datasets (eval only, never training)

Every adapter emits the same canonical shape: `corpus` (context units), `queries`, `qrels`.
Pin HF dataset revisions + test splits. Score with official metrics where they exist so
results are comparable to leaderboards.

| Tier | Dataset | `x → y` | Notes |
|---|---|---|---|
| Smoke / dev | Flickr30k (Karpathy 1k test) | image ↔ caption | ~6k vectors (1k images + 5k captions); reference R@1 89.6 / 76.8 |
| Smoke / dev | SciFact or NFCorpus (BEIR) | text query → passage | Non-trivial multi-gold qrels; ~5k docs |
| Main multimodal | MMEB retrieval meta-task, image/text tasks only (exclude VisDoc) | text/image/mixed query → image or caption | Official candidate sets, P@1; pinned test split |
| Speech | MAEB(v1) English speech retrieval tasks | speech ↔ text | Same MTEB-style ecosystem |
| Text baseline | MTEB/BEIR retrieval subset (3–5 tasks) | text → passage | Baseline for graph-branch gains |
| Deferred | ViDoRe v2 / VisDoc, MMEB-V2 video | — | Needs OCR/doc encoder / video support |

Notes:

- Image↔text benchmarks need two corpus views (images vs captions). The shared space
  means this can be one collection filtered by `modality`.
- Datasets with multiple gold evidence units (BEIR, ViDoRe-style qrels) enable context
  recall/precision; single-gold datasets use Recall@k / MRR / P@1.
- Size slices to fit the free DB budget (Section 7). Rotate slices per experiment rather
  than loading whole corpora.
- Graph branch coverage: text-side only, plus captions/transcripts where the dataset
  supplies them (no generation).

## 5. Architecture

```
dataset adapter → canonical context units → encoder adapter → upsert
                                                      ↓
query (text/image/audio/mixed) → retrieval API → Postgres + pgvector (ANN + filters)
                                                      ↓
                              graph branch (mini-AMR triplets, optional WWLK-P rerank)
                                                      ↓
                         hits + scores + provenance + matched triplets + trace_id
```

### Components

1. **Encoder adapter**
   - Wraps Sentence Transformers / ONNX Runtime / transformers with `trust_remote_code`.
   - Applies query/document prompts; records `model_id`, review/revision, prompt,
     preprocessing, dtype, quantization, dim.
   - Pluggable interface so a doc-capable encoder can be added later.
2. **Canonical context unit** (unit of indexing/retrieval)
   - `source_id`, `unit_id`, `modality` (`text` / `image` / `audio`), content or asset ref,
     `locator` (char offsets / page / bbox / timecodes), `content_hash`, dataset metadata.
   - Deterministic IDs: `hash(source_id, locator, content_hash)` — idempotent re-ingest.
3. **Ingestion pipeline**
   - Adapter → units → embed (batch, resumable) → upsert embeddings + provenance +
     graph rows/triplets in one transaction; write an ingestion manifest
     (dataset revision, model revision, dim, metric, row counts).
   - Re-embedding is versioned; indexes are tagged with an `index_version`.
4. **Storage (single DB: Postgres + pgvector)**
   - Vectors, provenance, traces, graph triplets all in one Postgres database.
   - Keep a thin storage interface so heavier runs can swap in local Qdrant/LanceDB.
5. **Retrieval API** (FastAPI)
   - `POST /search` (query text/image/audio/mixed, filters, top_k) → hits.
   - Text→doc-type filters (`modality`, `source_id`, `dataset`, etc.).
   - Returns score breakdown, provenance, matched triplets (if any), `trace_id`.
   - Persists a retrieval trace per request.
   - Endpoints sketch: `/health`, `/search`, `/trace/{id}`, `/ingest` (admin/local),
     `/eval` (or eval runs offline through the same `/search` path).
6. **Evaluation harness**
   - Runs queries **through the real retrieval API/DB path** (not an in-memory matrix),
     so ANN recall, filters, quantization and latency are measured as deployed.
   - Computes metrics against qrels, stores eval run + trace links.
7. **Graph branch (optional, Section 6)** — fused with dense retrieval.
8. **UI** — small Streamlit playground showing hits, provenance, trace, graph evidence.

## 6. Graph-based retrieval with minimal AMR

### 6.1 Extraction (choose v1)

- **Option A (recommended first): dependency-projected mini-AMR.** Small dependency
  parser → predicate + `ARG0` (subject) + `ARG1` (object), optional negation/modifier,
  sentence spans. Cheap, deterministic, runs on CPU in the free API.
- **Option B: small neural AMR parser**, index-time only (offline) for higher fidelity;
  query side uses the cheap extractor or a cached parse.
- Record `parser_version` and spans on every record.

### 6.2 Storage

```text
graph_triples(
  id, chunk_id, sentence_idx,
  pred_norm, arg0_norm, arg1_norm,
  polarity, span_start, span_end,
  parser_version, content_hash
)
-- indexes on normalized fields + inverted token/GIN index

amr_graphs(
  chunk_id, graph_json, parser_version
)
-- full graph for WL/WWLK reranking; optional for triplet-only mode
```

- Compact representation (triplets are the primary index; full graph JSON only when the
  WWLK experiment needs it) to respect the 500 MB free DB cap.
- Every row links to `chunk_id` / `source_id`, so results can cite matched triplets.

### 6.3 Retrieval flow

```
dense ANN (top-N)       ─┐
triplet index match     ─┼→ fuse (RRF; weighted only if tuned on dev) → optional WWLK-P rerank (top-k)
                          └→ hits + evidence + trace
```

- **Triplet branch**: role-aware normalized overlap (predicate + ARG0/ARG1, polarity),
  used for candidate recall; score = weighted Jaccard/Dice with partial argument credit.
- **Fusion**: Reciprocal Rank Fusion by default (no cross-branch score calibration);
  weighted convex fusion only after tuning on a dev split.
- **WWLK-P / WWLK_theta**: offline evaluation and top-k reranking only, not corpus-wide.
  Pairwise optimal-transport cost + memory + random OOV init make it unsuitable for the
  512 MB free API. Use the reference implementation
  (`flipz357/weisfeiler-leman-amr-metrics`, exposes WWLK / WWLK_theta / asymmetric
  `-prs p|r`) to validate on a tiny labeled set (e.g. Bamboo) and measure gains/cost.
  Pin seeds / `stability_level` for deterministic, reproducible scores.
  (Clarify with user what exact `WWLK_P` variant/formula is intended.)
- **Scope**: text queries/contexts; plus image captions / speech transcripts where the
  dataset already provides them. No generation of captions/transcripts.

### 6.4 Traceability of graph evidence

- Trace stores dense score, graph score, fused score, **matched triplets**, parser
  version, and model/index versions — so every hit is explainable and auditable.

## 7. Free, no-credit-card deployment

Verified Dec 2026; re-check at signup since terms change.

### Rejected options

| Option | Why not |
|---|---|
| Qdrant Cloud Free | Credit card required on file |
| Koyeb / Fly.io | Card required / Pro subscription |
| HF Docker or Gradio on CPU | Now requires paid PRO; free accounts limited to static Spaces + 2 ZeroGPU Gradio Spaces (5 GPU-min/day, account >30 days old) |
| Render Free Postgres | Expires after 30 days |
| Cloudflare Vectorize Free | 5M stored dims ≈ ~6,500 vectors @768-d (too small for COCO; OK for tiny slices only) |
| Oracle/other free VMs | Card for identity verification |

### Selected stack

| Layer | Choice | Limits to design around |
|---|---|---|
| DB: vectors + provenance + traces + triplets | **Supabase Free Postgres + pgvector** | 500 MB DB, 500 MB RAM, 2 projects, pauses after 7 days idle, **no auto backups**, 5 GB egress |
| Public API | **Render Free Web Service** (FastAPI, Docker) | 512 MB RAM, 0.1 CPU, spins down after 15 min (~1 min wake), ephemeral disk, 750 h/mo |
| UI | **Streamlit Community Cloud** (or static HF Space) | 690 MB–2.7 GB RAM, sleeps after 12 h, US only, no card |
| Offline embed/eval | Local Docker / Kaggle / Colab free GPU | Not used for serving |
| Backup/artifacts | GitHub Releases / HF Hub / Cloudflare R2 (10 GB free) | Deterministic re-ingest + dumps |

### Consequences & rules

- **One DB**, not Qdrant + Postgres. Keeps transactions, joins, joined provenance, and
  stays within "no card". Storage interface keeps local Qdrant/LanceDB possible.
- **Capacity budget:** 500 MB total for vectors + indexes + metadata + traces + triplets.
  - 768-d float32 ≈ 3 KB/vector; `halfvec` ≈ 1.5 KB/vector; binary/re-rank options possible.
  - Plan slices of tens of thousands of contexts; rotate per experiment; keep full data
    in pinned artifacts.
  - Keep embeddings, traces, and triplets column types compact (e.g. halfvec, JSONB).
- **No backups on free tier** → source of truth is pinned dataset + pinned model +
  deterministic IDs; scheduled local/CI dumps or re-ingest must rebuild the DB exactly.
  This also becomes a reproducibility test.
- **Cold starts / pausing:** Render spins down; Supabase may pause after a week of
  inactivity. Show loading/cold-start UX; acceptable for benchmark/demo; export backups.
  Avoid keeping it warm via disallowed tricks.
- **Model profile:** free API runs 100M-A30M int8 ONNX (75–96 MB graphs) to fit 512 MB
  alongside FastAPI and the mini-AMR extractor. Measure memory; if tight, keep the graph
  extractor lightweight or move graph rerank offline.
- **Public free deploy is a demo; the eval truth comes from local full-fat runs** (300M
  model), recorded and exportable.

## 8. Traceability model

Tables (Postgres):

- `sources` — uri, dataset, revision, license, content_hash.
- `chunks` (context units) — source_id, modality, locator, content_hash, text/asset ref.
- `embeddings` — chunk_id, model_id, model_revision, prompt, dim, dtype/quantization,
  index_version, vector.
- `ingestion_runs` — dataset revision, model revision, config hash, counts, timestamp.
- `graph_triples` / `amr_graphs` — see Section 6.
- `retrieval_traces` — trace_id, query, filters, top_k, candidate ids + scores
  (dense / graph / fused), matched triplets, model/index versions, latency, timestamp.
- `eval_runs` — dataset revision, query set, metrics, config, linked trace ids.

Rules:

- Deterministic point/row IDs and deterministic tie-breaking (by ID) so reruns on a
  pinned snapshot reproduce the same ranking.
- Every eval number links to trace IDs → exact hits/scores and versions.
- Every hit resolves to a `source` record (provenance complete check).
- Record nullable fields gracefully if graph branch is off.

## 9. Evaluation protocol

- Metrics: **Recall@k, nDCG@k, MRR, P@1**, plus p50/p95 latency, index size, RAM.
- Breakdown per modality and per dataset; report dense-only and graph variants.
- Run queries through the real API/DB path (ANN, filters, quantization).
- Ablations:
  - 300M vs 100M embedder; fp32 vs int8 ONNX.
  - Exact vs HNSW/quantized index.
  - Dense-only vs dense + triplet vs dense + triplet + WWLK-P rerank.
  - Fusion method (RRF vs weighted), top-k rerank budget.
- Traceability checks: every hit has provenance; graph hits include matched triplets;
  rerun on pinned snapshot reproduces ranking; DB can be rebuilt deterministically.
- Dev/test discipline: tune fusion weights/hyperparameters on dev splits only; final
  numbers on held-out official test splits.

## 10. Suggested repo layout

```text
omnitrail/
  core/        # canonical schema, IDs, hashing
  encoders/    # OmniDeBERTa ST / ONNX adapter, interface
  store/       # Postgres+pgvector schema, migrations, queries; storage interface
  ingest/      # dataset adapters, ingestion manifests
  graph/       # mini-AMR extraction, triplet indexing, fusion, WWLK-P hooks
  retrieve/    # retrieval pipeline, fusion, tracing
  api/         # FastAPI service
  eval/        # harness, metrics, adapters (BEIR/MMEB/MAEB-shaped)
  ui/          # Streamlit playground
  deploy/      # docker-compose (local), Render config, Supabase migrations
scripts/       # local runs, dumps, artifact export
tests/
```

## 11. Milestones

1. **M0 — Skeleton & budget.** Repo layout, config, canonical schema; local Docker dev
   stack (Postgres+pgvector, FastAPI, encoder); choose benchmark slices sized to 500 MB.
2. **M1 — Dense retrieval end-to-end.** Encoder adapter (300M local, 100M int8 ONNX),
   ingestion with provenance, retrieval API, traces; validate against published Flickr30k
   (R@1) and SciFact (nDCG).
3. **M2 — Graph branch.** Mini-AMR extraction, `graph_triples` storage, triplet candidate
   recall, RRF fusion, matched-triplet evidence in traces.
4. **M3 — WWLK-P experiment.** Integrate reference WWLK implementation offline; validate
   on tiny labeled set; rerank top-k; report incremental gains and cost.
5. **M4 — Free deployment.** Supabase migrations + Render API (100M int8 ONNX) +
   Streamlit UI; cold-start/pause checks; backup/export + deterministic rebuild test.
6. **M5 — Benchmark sweep & ablations.** MMEB retrieval (supported tasks), MAEB English
   retrieval, BEIR text subset; model/quantization/graph ablations; traceability checks;
   export results.
7. **Later / optional.** Small neural AMR parser; full-graph WWLK features; second
   doc-capable encoder for visual-document track; edge/local mode (LanceDB/SQLite-vec);
   Qdrant for larger scales if a card-free host appears.

## 12. Risks & open questions

**Risks / watch-outs**

- Free-tier limits change; validate before signup. Qdrant Cloud card requirement and
  HF Spaces change were recent (Dec 2026).
- 512 MB Render RAM is tight for encoder + extractor; measure and drop to smaller
  extractor if needed.
- 500 MB Supabase cap may require rotating slices and compact types; traces/triplets
  grow per query/ingest.
- Supabase pause after inactivity + Render cold starts; not for guaranteed uptime.
- WWLK-P pair cost + nondeterministic init (pin seeds/stability level).
- English-only encoder; no OCR/documents; audio speech-only.

**Open decisions**

1. Mini-AMR v1: dependency-projected triplets vs small neural AMR parser.
2. Graph branch scope: text only, or also captions/transcripts where provided.
3. Deployment emphasis: public free demo (Render+Supabase+Streamlit, 100M) vs fully local
   edge/full-stack (300M + local DB, optional tunnel); or both as planned.
4. Exact definition/variant of `WWLK_P` the user intends.
5. Accept slicing benchmarks to ~tens of thousands of context units to fit free DB.

## 13. Reference links

- OmniDeBERTa paper: https://arxiv.org/abs/2612.11176 ; model collection:
  https://huggingface.co/collections/knowledgator/omnideberta-6b16979f305fbb0d598921eb
- MMEB / MMEB-V2: https://huggingface.co/datasets/TIGER-Lab/MMEB-V2
- MAEB: https://huggingface.co/papers/2602.16008
- ViDoRe v2 (deferred): https://huggingface.co/blog/manu/vidore-v2
- WWLK AMR metrics reference implementation:
  https://github.com/flipz357/weisfeiler-leman-amr-metrics
- "Weisfeiler-Leman in the Bamboo" (TACL 2021): https://aclanthology.org/2021.tacl-1.85.pdf
- Supabase pricing/free limits: https://supabase.com/pricing
- Render free tier: https://render.com/docs/free
- Streamlit Community Cloud limits: https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app
- Cloudflare Vectorize pricing: https://developers.cloudflare.com/vectorize/platform/pricing/
