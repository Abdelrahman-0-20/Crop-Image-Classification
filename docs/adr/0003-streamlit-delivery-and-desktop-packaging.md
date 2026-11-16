# ADR-0003: Streamlit as the delivery surface, desktop packaging as a launcher

## Status
Accepted

## Context
The user wants a "model app with Streamlit". The app must classify uploaded crop images
locally (CPU), show confidence, and be shareable. A desktop distribution is desirable but
must not multiply maintenance cost.

## Decision
Ship a Streamlit app (`app/streamlit_app.py`) as the primary interface. Desktop use is
covered by `packaging/launch_desktop.py`: it starts the local Streamlit server and opens a
window (pywebview if installed, else the default browser) — no separate UI codebase.

## Consequences
- (+) One UI codebase; fast iteration; built-in widgets for upload/visualization.
- (+) Desktop access without forking the UI (launcher is ~1 stdlib script).
- (−) Streamlit has a startup cost and a Python runtime requirement for end users.
- (−) If footprint matters later, a Tauri/webview wrapper replaces the launcher without
      touching the model or app logic (see `packaging/README.md` decision table).

Alternatives considered: Electron/Tauri full app now (rejected: 80–150MB installer and a
second UI codebase for a data-science app), Gradio (rejected: user explicitly asked for
Streamlit), FastAPI + SPA (rejected: more moving parts than needed for local use).
