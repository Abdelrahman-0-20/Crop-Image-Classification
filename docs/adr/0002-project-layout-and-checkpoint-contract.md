# ADR-0002: Layered source layout with a single interface contract (config.py)

## Status
Accepted

## Context
The project spans data preparation, model training, evaluation, inference, and a Streamlit
UI — likely built by multiple contributors/agents in parallel. The training side produces a
checkpoint that the inference side consumes; schema drift between them breaks the app
silently at runtime.

## Decision
Adopt a layered `src/` package layout (`src/data`, `src/models`, `src/training`,
`src/evaluation`, `src/inference`) with entry points in `scripts/` and `app/`. A root-level
`config.py` is the single source of truth for paths, hyperparameters, and the **exact
checkpoint schema** (keys, types) and **prediction result schema** shared across modules.
The split (`artifacts/split.json`) is materialized once and reused by training and
evaluation for reproducibility.

## Consequences
- (+) Training and inference can be developed in parallel against a written contract.
- (+) Reproducibility: seed, split, class order, and normalization live in artifacts.
- (−) `config.py` is a shared file — changes are cross-cutting and need coordination.
- (−) Slightly more ceremony than a single notebook; justified by multi-module scope.

Alternatives considered: notebooks-only (rejected: not reproducible/testable),
microservices (rejected: overkill for one model + one UI), pickling the whole model
`torch.save(model)` (rejected: fragile across code/versions; state_dict + schema wins).
