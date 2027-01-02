# Premium Batch 079 — SCADA Telemetry, Metering and Data Quality Engineering

**Status:** Curriculum draft; owner review required. Not approved for model training.

## Objective
Build reliable operational data flows from field devices to control rooms, reports and financial settlement.

## Architecture
Map sensors, meters, inverters, RTUs, gateways, communication links, time servers, SCADA servers, historians and reporting systems. Identify data ownership and trust boundaries.

## Protocol and integration
Understand the purpose of common industrial protocols and gateway translation without assuming vendor implementations are interchangeable. Record register maps, scaling, units, polling intervals, quality flags and firmware versions.

## Time integrity
Use consistent time zones, synchronization, daylight-saving handling where relevant, clock drift monitoring and event ordering. Preserve original timestamps and transformations.

## Data validation
Detect missing values, stale tags, out-of-range readings, duplicated samples, unit mismatch, scaling errors and meter-versus-inverter reconciliation differences.

## Metering governance
Separate operational telemetry from revenue-grade metering. Confirm meter ownership, calibration, sealing, data access, approved settlement process and dispute procedures under the applicable framework.

## Reporting controls
Document formulas, exclusions, data cut-off times and correction approvals. Keep reproducible reports and raw source exports.

## Practice
A dashboard shows generation 7% higher than the settlement meter. Create a reconciliation tree covering timestamps, units, boundaries, losses and meter status.

## Mastery standard
Every KPI must have a defined formula, source, time basis, quality rule and accountable owner.