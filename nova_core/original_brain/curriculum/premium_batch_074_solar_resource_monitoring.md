# Premium Batch 074 — Solar Resource Monitoring and Sensor Operations

**Status:** Curriculum draft; owner review required. Not approved for model training.

## Objective
Design a dependable resource-monitoring programme that produces traceable data for operations, performance analysis and lender reporting.

## Measurement architecture
Identify reference cells, pyranometers, ambient and module-temperature sensors, wind sensors, rain gauges where justified, soiling stations and plant meters. Select instruments to match the measurement purpose, environment and required accuracy.

## Installation and commissioning
Define location, orientation, tilt, levelling, mounting, shading clearance, cable routing, grounding, logger configuration and time synchronization. Record serial numbers, calibration certificates, installation photographs and as-left settings.

## Maintenance
Create daily automated plausibility checks, scheduled cleaning, inspection, calibration and replacement procedures. Track sensor drift, broken cables, water ingress, bird fouling, shading growth and logger communication failures.

## Data validation
Flag impossible values, flatlines, spikes, time shifts, duplicate records and disagreement between redundant sensors. Preserve raw data and store corrected data separately with reason, timestamp and approver.

## Performance use
Explain how irradiance measurement uncertainty propagates into normalized performance metrics and yield comparisons. Avoid treating a single sensor as ground truth without checking representativeness.

## Practice
A reference sensor reports a sudden 18% irradiance drop while nearby sensors and weather observations remain stable. Build a safe diagnostic sequence and specify which data should remain unchanged.

## Mastery standard
Every reported measurement must have an instrument identity, calibration history, time basis, quality flags and auditable correction history.