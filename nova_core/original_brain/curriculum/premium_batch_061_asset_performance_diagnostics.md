# Premium Batch 061 — Solar Asset Performance Diagnostics and Root-Cause Analysis

**Status:** Curriculum draft; owner review required. Not approved for model training.

## Objective
Diagnose underperformance using measured evidence, normalized comparisons and structured fault isolation.

## Key metrics
Understand actual energy, expected energy, specific yield, performance ratio, availability, capacity factor, clipping, curtailment, soiling loss and degradation. Define every metric's boundary, time interval and data source before comparison.

## Data quality first
Check timestamp alignment, time zone, missing intervals, sensor calibration, irradiance sensor cleanliness, meter quality, inverter status, data gaps and duplicate records. Bad telemetry can mimic plant faults.

## Diagnostic sequence
1. Confirm the revenue or generation meter and reporting period.
2. Compare irradiance and weather against the expected resource.
3. Compare inverter-level output and status codes.
4. Inspect string current/voltage imbalance and DC faults.
5. Review temperature, soiling, shading and vegetation.
6. Check grid outage, curtailment and export limitations.
7. Compare actual configuration with as-built design.
8. Form a root-cause hypothesis and test it with independent evidence.

## Loss tree
Separate resource deviation, availability, electrical loss, thermal loss, soiling, mismatch, degradation, clipping, auxiliary consumption, grid unavailability and curtailment. Avoid counting the same loss twice.

## Corrective action
For each issue record symptom, evidence, cause confidence, energy impact, safety risk, corrective action, owner, deadline and post-repair verification.

## Practice
Given fictional daily data with irradiance decline, one inverter outage and missing meter intervals, identify which conclusions are supported and which remain uncertain.

## Mastery standard
The learner must not confuse correlation with cause, must quantify uncertainty and must verify recovery after intervention.