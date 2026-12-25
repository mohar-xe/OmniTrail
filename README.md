# OmniTrail

> Traceable multimodal retrieval — pick the trail, not the tale.

OmniTrail is a retrieval-only multimodal RAG system (text, images, speech) built on a
single compact encoder (OmniDeBERTa), with production-grade, traceable storage and an
optional graph-based retrieval branch (minimal AMR triplets / WWLK-P).

- No generation in the loop: the answer is retrieved context plus its provenance.
- Traceability: every hit resolves to a source, model/index version, and retrieval trace.
- Zero-cost, no-credit-card deployment path.

See [PLAN.md](./PLAN.md) for the full plan, architecture, benchmarks, and milestones.
