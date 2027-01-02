# Premium Batch 066 — Inverter Controls, Grid Support and Plant-Level Behaviour

**Status:** Curriculum draft; owner review required. Not approved for model training.

## Objective
Understand inverter operating modes and how plant controls interact with grid requirements.

## Core functions
Study MPPT, DC operating windows, active-power limits, reactive-power control, power factor, ramp-rate control, voltage and frequency response, ride-through behaviour and anti-islanding concepts. Actual requirements depend on the applicable grid code and connection agreement.

## Plant control architecture
Distinguish inverter-level controls, plant power controller, SCADA, protection relays, meters and utility dispatch interfaces. Define control authority, command priority, fallback mode, telemetry and event logging.

## Design checks
Review DC/AC ratio, clipping, inverter loading, temperature derating, reactive-power headroom, harmonics, fault contribution, transformer compatibility and environmental operating limits.

## Commissioning
Verify firmware versions, settings files, protection coordination, communication links, active/reactive response, ramp rates, export limits and fail-safe behaviour. Keep approved settings backups and change records.

## Grid interaction
Understand how reactive power and voltage support can affect available active power. Distinguish plant capability from contractual obligation and actual utility acceptance.

## Cyber and operational safety
Restrict configuration access, use authenticated change processes, maintain firmware inventory and test changes before production deployment. Do not expose control interfaces directly to the public internet.

## Practice
A plant controller receives an export-limit command but inverter telemetry disagrees. Create a safe diagnostic sequence that preserves protection and records evidence.

## Mastery standard
Explain the full command path and distinguish control failure, communication failure, protection trip and genuine resource limitation.