# Phase 2 execution plan

The human instructed continuation without routine approval pauses. This phase
uses the completed reduced Phase 1 artifacts; it launches no detector training
and never restarts the omitted comparisons.

1. Verify the selected seed-17 checkpoint and all three ensemble training
   archives/config/checkpoint fingerprints against Phase 1 selection. Resolve
   validation/test images from the primary official whole-video manifest.
2. Fix characterization gaps before measurement: sorted prediction class labels
   must align with sorted matching scores; unreadable frames must fail rather
   than silently changing denominators; isotonic equal-score observations must
   receive a common fitted probability. Add regressions.
3. Cache real detector predictions with explicit 640px, CUDA, confidence 0.15,
   NMS IoU 0.5, max 300 detections and seed 17. These match the downstream detector
   configuration, rather than the low-threshold E1 AP protocol. Store per-image
   boxes/classes/scores, original GT and image hashes. No test-driven threshold
   or model selection. Reuse verified completed cache cells after interruptions.
4. Collect clean validation/test predictions for the three completed training
   seeds. For the representative detector additionally collect both splits at
   Gaussian corruption sigma 0.1–0.5 (clean sigma 0 is reused). Noise standard
   deviation is sigma times 255 on uint8 BGR channels, clipped to [0,255]. This is
   an artificial corruption probe, not a validated physical thermal-noise model.
5. Fit Platt and isotonic per class on clean validation detections. Select method
   by leave-one-original-video-group-out validation ECE, with deterministic Platt
   tie break. Then refit on all clean validation detections and freeze before
   test metrics. Classes lacking usable calibration observations stay unsupported;
   do not invent probabilities. Report fold support and single-label cases.
6. Compute fixed/adaptive 15-bin ECE, Brier, NLL and reliability bins for raw,
   Platt, isotonic and selected maps, per class and corruption level. Test is
   evaluation only. Report degradations honestly; calibration cannot recover
   missed detections or repair the poor Phase 1 AP.
7. Use the three member-specific validation-fitted maps on clean test predictions.
   Associate member boxes to representative detections by class and IoU >= 0.5,
   one-to-one; record missing-member support separately. Report variance of
   calibrated member probabilities and association with representative TP error,
   including the detection-conditional/anchor-only limitation.
8. Simulator empirical tables derive ONLY from validation detections at each
   corruption, with class-specific TP/FP score samples, observed counts,
   per-object sensitivity and FP/frame. No unsupported moments or assumed
   conversion from image area to reserve cells. Save schema/version/hash and
   detector/data/source fingerprints. Later simulator integration is a separate
   phase; preserve the historical table instead of overwriting it.
9. Save all configs, environment, genuine source archives, raw predictions,
   calibrator maps, metrics and failure/resumption states. Generate 300 DPI PNG
   and vector PDF reliability figures from saved results. Run lint/types/tests,
   update documentation and produce a Phase 2 walkthrough before later phases.

No data download, Git setup, file deletion or system-wide install is included.
