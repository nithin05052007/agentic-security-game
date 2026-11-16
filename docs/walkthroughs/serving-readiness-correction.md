# Serving Readiness Correction

## What changed

- `/health` now reports `degraded` when detector weights are missing, matching `/frame`'s HTTP 503 behavior.
- The health response reports the model's exposed device only when available, otherwise `unknown`; it no longer claims CPU unconditionally.
- Startup logging describes the detector as unavailable instead of calling it a mock detector.
- Deployment documentation now describes both readiness states.
- Added a regression test for a missing detector.

## What was measured

No performance or scientific experiment was run. The correction is a service-state contract change.

## Verification

The API tests use in-process ASGI transport instead of Starlette `TestClient`.
Follow-up checks established that the Windows socketpair hang occurs inside the
sandbox. The loopback check and API integration tests pass outside it; the blanket
Windows skips have been removed. See [the serving integrity follow-up](phase-7-serving-integrity.md)
for current verification artifacts.

## Deviations and open questions

The service still uses module-level state and fixed demo grid/filter defaults.
D1–D4 were confirmed on 2026-10-25 for future research runs; serving defaults are
demo settings and do not establish validated detector or filter performance.

## Known risks

The detector readiness check only confirms that the model object loaded. It does not validate weight integrity, calibration provenance, or inference health.
