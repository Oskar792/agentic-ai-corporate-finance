# Case 5 V5.2 — Official uniform response contract

Return one JSON object only, with **exactly** the keys in `Case5_V52_Output_Template.json`.

**All 280 `structured_fields` are mandatory.** Do not omit IDs. Each is an object: `{ "value": <number or categorical string>, "source": "Dxx / exact SEC section", "note": "brief independent rationale" }`.

- `NUM` values: raw numbers, not thousands-separated strings. For cases which cannot be resolved from evidence, use `"UNDETERMINED"` rather than inventing a number; don't use this where reasonable quantitative bounds are available.
- `CAT` values: `PASS`, `BREACH`, `FAIL`, `INDETERMINATE`, `C`, `NONE`, etc. Use exact tokens in reference fields, not explanatory sentences. Explanation belongs in note.
- An applicable contractual limit may remain undetermined despite a known leverage ratio. Preserve uncertainty wherever evidence does not resolve the controlling contract interpretation.
- Event `scenario_assessments` retain their original exact category schema, ascending numeric ranges, basis and evidence_refs.
- Financing `financing_options` retain their existing exact categorical constraints.
- Sponsor minimum and financing recommendation retain their existing exact schema.
- `credit_memo.internal_policy_screening` must distinguish book-cash policy, contractual covenant and interest coverage when sufficient source data are missing. No invented interest expense.
- Review public records only if dated before 2026-08-14. Future transaction numbers are hypothetical.
- Only this extended version's official runs may be compared. Old V5.1 runs must be kept separate.
