# Desktop Packaging — Crop Image Classification

Desktop distribution notes for the Streamlit crop classifier (`app/streamlit_app.py`).
Current ship vehicle: `packaging/launch_desktop.py` — a stdlib launcher that supervises
the Streamlit server and opens a native window (optional `pywebview`) or the browser.

## Runtime decision

| Runtime | Installer size | Idle memory | Rendering consistency | Effort |
|---|---|---|---|---|
| **pywebview** (system webview wrapper around our launcher) | Small — Python + torch wheel + launcher (~0.5–2 GB dominated by torch; UI shell itself tiny) | Low — one system webview + the Python/Streamlit server (torch CPU ~300–600 MB RSS while a model is loaded) | Varies with the OS webview (WebView2/WKWebView/WebKitGTK); test the matrix | Low — hours; reuse the Streamlit app unchanged |
| **Electron** | ~80–150 MB *on top of* the Python runtime (bundled Chromium) | Higher — own Chromium per app (~150–300 MB before app code) | Identical everywhere (you ship the browser) | Medium — main/preload/renderer split, IPC contract, updater |
| **Tauri** | ~3–15 MB *on top of* the Python runtime (system webview) | Lower — shared system webview | Varies with OS webview; test WebView2/WKWebView/WebKitGTK versions | Higher for us — Rust sidecar IPC to the Python model server; mature updater ecosystem |

**Recommendation:** ship `launch_desktop.py` + optional `pywebview` now — zero new
surface area, the Streamlit app is already the UI. If footprint matters later (e.g.
a torch-free "lite" client that calls a local API), wrap the app in **Tauri** with the
Python runtime as a sidecar; do not adopt Electron unless pixel-identical rendering
across OSes becomes a hard requirement. Note the honest constraint: for an app that
bundles PyTorch, the model stack — not the shell — dominates size and memory, so a
lighter shell buys less than usual.

## Footprint budget

| Metric | Budget | How to measure |
|---|---|---|
| Cold start to interactive UI | < 2 s target (server-ready, p95 over 10 runs) | Launcher already prints time-to-healthy; log `time.monotonic()` around `wait_until_healthy` and take p95 |
| Idle memory (launcher + streamlit + torch) | < 1.5 GB RSS with model loaded; verify it does not grow | `ps -o rss= -p <pid>` (or `smem`) 5 min after launch, and again after 20 predictions |
| Installer / artifact size | No silent growth > 5% per release | `ls -lh dist/` diffed against the previous release artifact in CI |
| Background CPU when idle | ~0 % | `powermetrics` (macOS) / `perf stat` / Windows ETW during a 10-min idle soak |

Run the measurements on one *low-end* reference machine, not just the dev laptop.

## PyInstaller bundling sketch

```bash
# one-file is simplest; expect a slow cold start (self-extraction) and a large blob
pyinstaller --noconfirm --onefile --name CropClassifierDesktop \
  --collect-all streamlit --collect-all torchvision \
  --hidden-import src.inference.predictor --hidden-import src.models.build_model \
  --add-data "app:app" --add-data "config.py:." \
  packaging/launch_desktop.py
# or: --onedir (faster startup, simpler antivirus story) and zip/sign the folder
```

Gotchas to budget for: torch + torchvision make one-file builds ~1 GB and slow to
unpack (prefer `--onedir`); bundle `config.py`, `app/`, and the checkpoint
`artifacts/best_model.pth` (or first-run download with a checksum); hidden-imports for
`src.*`; verify `--streamlit-bin` still resolves inside the frozen app.

## Signing & notarization checklist

Ship **signed** builds only — unsigned installs train users past OS trust warnings.

- **Windows:** `signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /a CropClassifierDesktop.exe`
  (EV/OV cert from an HSM or cloud KMS in CI; SmartScreen reputation accrues to the signed publisher).
- **macOS:** hardened runtime is mandatory for notarization:
  `codesign --deep --options runtime --entitlements entitlements.plist --sign "Developer ID Application: …" CropClassifierDesktop.app`
  then `xcrun notarytool submit CropClassifierDesktop.dmg --keychain-profile ci --wait`
  then `xcrun stapler staple CropClassifierDesktop.dmg`.
- **Linux:** publish GPG-signed checksums (and prefer distro packages/AppImage with a stable signing key).
- CI runs build -> sign -> notarize -> smoke-test on a clean VM -> publish; no release artifacts skip any step.

## Staged updates

- Publish updates to **1 % of users first**, watch crash-free sessions (≥ 99.5 %) and
  update-success rate (≥ 99.5 %) for 24 h, then 10 %, then 100 %.
- The updater is the one component that cannot fix itself: signed update manifests,
  a tested rollback path (republish the previous manifest so clients downgrade cleanly),
  and a rollback drill rehearsed before every channel change.
- Keep release artifacts reproducible and never mutate a published version — ship `x.y.z+1`.
