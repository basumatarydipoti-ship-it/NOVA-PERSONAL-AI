# Premium Knowledge Batch 023 — Solar SCADA, Meter Data, Analytics and Cybersecurity

**Status:** Original curriculum draft; pending owner review. **Language:** English/Hindi. **Domain:** Digital operations.

## 1. Monitoring architecture
A plant monitoring stack may include inverter controllers, meters, weather stations, string monitors, protection relays, gateways, SCADA servers, historian databases and remote dashboards. Document signal ownership, sampling interval, time zone, units, scaling and communication path.

## 2. Data quality
Check timestamp drift, missing intervals, duplicate records, sensor calibration, stuck values, outliers, unit conversion and daylight-saving or timezone handling. Flag suspect data rather than silently interpolating it. Preserve raw records alongside cleaned datasets.

## 3. Useful signals
Potential signals include AC and DC power, voltage, current, frequency, power factor, inverter state, module or ambient temperature, irradiance, wind, meter import/export, alarms and breaker status. Interpret signals together. A low output reading without irradiance context is not enough to diagnose underperformance.

## 4. Performance analytics
Compare expected and actual generation using weather-normalized baselines. Segment by inverter, MPPT, string, time and operating state. Use control charts or anomaly detection carefully; changing weather, maintenance and sensor drift can create false alerts. Every alert needs a response owner and triage process.

## 5. Metering and reconciliation
Reconcile inverter totals, plant controller totals, revenue meters, auxiliary meters and utility statements. Explain expected differences from measurement class, location, losses, timing and settlement rules. Revenue settlement must use the contractually designated meter and process.

## 6. Cybersecurity basics
Segment operational technology (OT) from corporate IT. Restrict remote access, use multifactor authentication where supported, unique accounts, least privilege, secure remote gateways, patch management and backups. Disable unused services. Do not expose control interfaces directly to the public internet.

## 7. Incident response and recovery
Maintain asset inventory, network diagrams, configuration backups, access logs, vendor contacts and incident playbooks. Define who can isolate remote access and how operations continue safely. Test restoration of configurations and historian data. A backup is not proven until restore is tested.

## 8. Vendor and data ownership
Contracts should define owner access, data export, retention, cybersecurity duties, vulnerability notification, remote support windows, credential management, software updates and end-of-contract transition. Ensure the owner can access raw data without permanent vendor lock-in.

## 9. Practice prompts
1. Why can an SCADA zero reading be a communications fault?
2. Design checks for time-series data quality.
3. Explain why inverter energy and revenue-meter energy differ.
4. List controls for secure remote access.
5. What must be in a vendor data-handover clause?

**Hindi anchor:** पर्यवेक्षण प्रणाली, मापन डेटा, समय-मुद्रा, डेटा गुणवत्ता, साइबर सुरक्षा, दूरस्थ पहुँच.

**Security note:** These are defensive concepts. Plant control networks should be designed and operated by qualified OT/IT security professionals.