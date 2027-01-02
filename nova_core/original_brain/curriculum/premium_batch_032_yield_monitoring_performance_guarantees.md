# Premium Batch 032 — Yield Monitoring and Performance Guarantees

**Status:** Curriculum draft; pending owner review. Not approved training data.

## Objective
Measure plant performance correctly, distinguish equipment problems from external losses and enforce contractual guarantees fairly.

## 1. Measurement architecture
Map revenue meter, check meter, inverter telemetry, weather station, irradiance sensors, module temperature, ambient temperature, wind, soiling sensors and SCADA timestamps. Confirm calibration, placement and data ownership.

## 2. Core indicators
Track energy (kWh/MWh), specific yield (kWh/kWp), performance ratio (PR), availability, inverter uptime, clipping, curtailment, auxiliary consumption and losses. Define numerator, denominator, time window and exclusions for every KPI.

## 3. Data quality
Check missing intervals, duplicate timestamps, time-zone errors, sensor drift, stuck values, communication outages and meter disagreement. Preserve raw data and document every correction.

## 4. Expected versus actual
Compare measured output with a documented reference model adjusted for irradiance, temperature, equipment configuration and agreed test conditions. Separate resource variation from plant underperformance.

## 5. Loss tree
Classify losses into resource, shading, soiling, temperature, mismatch, DC wiring, inverter, transformer, grid outage, curtailment, planned maintenance and unplanned downtime. Assign each loss to a responsible party only where evidence supports it.

## 6. Guarantees
Read the contract definition of guaranteed PR, energy, availability, degradation and capacity. Understand test method, correction formula, uncertainty, exclusions, liquidated damages cap, notice period and dispute process.

## 7. Degradation and warranty
Track module degradation, inverter failure rates, replacement history and warranty claims. Compare observed trends against contractual warranty terms and independent engineering expectations.

## 8. Monthly review
Investigate deviations by inverter/string, time, weather and event. Prioritise actions by lost energy, safety, recurrence and repair cost. Verify corrective action by measuring post-repair performance.

## Exercise
Create a monthly performance report with a loss waterfall and an evidence-backed explanation for a hypothetical 8% yield shortfall.

## Key principle
A low generation month is not automatically EPC failure. Diagnose the cause, quantify it and apply the contract's measurement rules.