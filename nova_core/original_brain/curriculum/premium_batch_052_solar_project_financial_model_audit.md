# Premium Batch 052 — Solar Financial Model Audit and Decision Quality

**Status:** Curriculum draft; pending owner review. Not approved training data.

## Objective
Audit project-finance models for formula integrity, assumption quality, consistency and decision usefulness.

## 1. Model architecture
Separate inputs, calculations, outputs and checks. Use clear units, dates, named assumptions, version control and a change log. Avoid hidden hardcodes inside formulas.

## 2. Operating model
Link capacity, generation, degradation, availability, curtailment, auxiliary use, tariff, losses and collection timing. Reconcile energy units and billing basis.

## 3. CAPEX and funding
Include development, land, EPC, evacuation, contingency, financing fees, interest during construction, taxes and working capital. Model equity drawdown and debt drawdown according to actual funding conditions.

## 4. Debt schedule
Calculate opening balance, drawdown, interest, principal, fees, reserves and closing balance. Check repayment dates, grace period, sculpting and covenant definitions against lender documents.

## 5. Cash flow and returns
Distinguish project cash flow, equity cash flow, accounting profit and cash available for distribution. Define IRR, NPV, DSCR and other metrics precisely; state timing conventions.

## 6. Integrity checks
Add balance checks, sources-and-uses equality, debt roll-forward, tax reconciliation, generation reconciliation and no-negative-capacity checks. Test formulas with simple known cases.

## 7. Sensitivity and scenarios
Stress tariff, yield, CAPEX, OPEX, interest, delay, curtailment, degradation and collections. Show combined downside scenarios, not just one-variable tables.

## 8. Independent review
Trace material assumptions to source documents. Lock formula cells appropriately, inspect circular references, review macros and compare outputs to an independently built simplified model.

## Exercise
Audit a fictional model with an omitted evacuation cost, an incorrect debt repayment start date and a hardcoded revenue cell. Explain the impact on investment conclusions.

## Key principle
A polished spreadsheet is not a reliable model until its assumptions and formulas are independently tested.