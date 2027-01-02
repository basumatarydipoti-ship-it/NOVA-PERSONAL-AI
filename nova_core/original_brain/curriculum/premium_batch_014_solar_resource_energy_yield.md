# Premium Knowledge Batch 014 — Solar Resource Assessment and Energy-Yield Modelling

**Status:** Original curriculum draft; pending owner review. **Language:** English/Hindi. **Domain:** Solar project engineering.

## 1. Resource assessment purpose
A solar resource assessment estimates the long-term solar energy available at a specific site and how much a defined plant configuration may convert into deliverable AC energy. It is not a single sunshine-hours figure. It combines location, weather history, module plane, shading, equipment, losses, operating assumptions and uncertainty.

## 2. Weather datasets
Common inputs include global horizontal irradiance (GHI), direct normal irradiance (DNI), diffuse horizontal irradiance (DHI), ambient temperature, wind speed and albedo. Satellite-derived datasets provide broad coverage; ground measurements can improve site representation when instruments are calibrated, maintained and operated for a sufficient period. Check dataset period, spatial resolution, missing data, bias and representativeness.

## 3. Transposition and array plane
Modules receive irradiance on their plane, not necessarily the horizontal plane. Transposition models estimate plane-of-array irradiance from horizontal components using tilt, azimuth and sky conditions. Bifacial systems also depend on rear-side irradiance, ground reflectance, row geometry and shading. Record orientation conventions and coordinate system.

## 4. Energy-yield chain
A model typically estimates incident plane-of-array irradiation, applies optical and thermal effects, converts irradiance to DC output, models mismatch and DC wiring, applies inverter conversion and clipping, then accounts for AC losses, transformer losses, availability and curtailment. Keep loss definitions explicit to avoid double counting.

## 5. Loss categories
Evaluate horizon and near shading, soiling, IAM, module temperature, low irradiance, mismatch, degradation, DC cable, inverter, AC cable, transformer, auxiliary consumption, downtime and grid curtailment. Some losses interact; simple addition may be inaccurate. Use a documented model and sensitivity checks.

## 6. P50 and P90
P50 is a median-style exceedance estimate under a specified modelling framework; P90 is a more conservative exceedance level. Their meaning depends on uncertainty treatment and time horizon. Do not call P90 a guarantee. Separate interannual variability, model uncertainty, measurement uncertainty and operational risk.

## 7. Model validation
Compare model output with quality-controlled measured generation when available. Normalize for irradiance, temperature, outages and curtailment. Check whether the model systematically over- or under-predicts. Do not calibrate only to one unusual year and assume future performance is proven.

## 8. Reporting
State site coordinates, data sources and periods, plant configuration, DC and AC capacity, assumptions, loss tree, uncertainty method, P50/P90 definitions, exclusions and version of software. Provide monthly and annual energy, not only a single headline number.

## 9. Practice prompts
1. Distinguish GHI, DNI and DHI.
2. Why can two nearby sites have different usable solar resources?
3. Explain why P90 is not a guarantee.
4. Build a loss tree without double counting.
5. Name the data required to validate an energy-yield model.

**Hindi anchor:** सौर संसाधन, क्षैतिज विकिरण, तल-पर-विकिरण, ऊर्जा अनुमान, हानि, अनिश्चितता.