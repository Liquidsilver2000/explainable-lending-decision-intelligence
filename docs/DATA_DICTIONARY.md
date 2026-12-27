# Data dictionary

All rows are fictional and generated at runtime from a user-selected seed.

| Field | Meaning |
|---|---|
| `annual_income_k` | Synthetic annual income in thousands of currency units |
| `debt_to_income` | Synthetic debt-to-income ratio |
| `revolving_utilization` | Synthetic revolving-credit utilization ratio |
| `recent_delinquencies` | Synthetic recent delinquency count |
| `member_tenure_years` | Synthetic relationship tenure |
| `savings_months` | Synthetic savings buffer in monthly units |
| `recent_inquiries` | Synthetic recent credit inquiry count |
| `synthetic_member_segment` | Fictional segment used only for diagnostics; excluded from model inputs |
| `default_event` | Simulated binary outcome; not a real credit result |
| `estimated_default_probability` | Calibrated model output for the selected run |
| `review_flag` | Whether the simulated probability meets the user-selected threshold |
