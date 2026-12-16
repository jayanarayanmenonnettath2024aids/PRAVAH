# 0017 · Separate reconstruction, forecasting and scenario evidence

Accepted for the 12 December 2026 research release. Extends ADRs 0002, 0009 and 0013.

1. When compatible annual rail history and three control sets are available, use the 95% history and 5% controls-only seed with iterative proportional fitting. Keep the flat baseline for missing history. Report what information each comparison receives, all control residuals and the new-cell slice.
2. Evaluate forecasts using only data available to the origin. Use seasonal fallback for sparse denominators. Preserve each issued forecast and score it without regeneration. Keep the pooled growth forecast experimental until future evaluations support promotion.
3. Train district models on training-to-training flows only. Retain an unchanged coverage panel alongside the expanded panel. Disclose that state-pair group totals are supplied for the mapped subset.
4. Validate road assignment with grouped holdouts that include zero-load sites. Document whether target units are rupees, transactions or tonnes. Treat toll counts as an indirect check.
5. Use aligned fiscal years for the corridor reference. Keep assumptions, eligibility, capacity and the model release in exports.

Future changes should record the hypothesis, input snapshot, baselines, split, acceptance rule, full outcome including losses, decision and next check. See the [research record](../../../research/upgrade_2026-12-12/DECISIONS.md).
