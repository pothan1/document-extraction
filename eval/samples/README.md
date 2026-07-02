# Eval samples

Drop sample documents here alongside a gold-label JSON file.

```
eval/samples/
  invoice1.pdf
  invoice1.pdf.expected.json     # gold fields for invoice1.pdf
  report1.pdf
  report1.pdf.expected.json
```

The gold JSON should contain the fields you expect the chosen schema to extract,
e.g. for the `invoice` schema:

```json
{
  "invoice_number": "INV-1042",
  "invoice_date": "2026-01-15",
  "vendor": "Acme Corp",
  "currency": "USD",
  "total": "1240.00"
}
```

Only fields present (non-null) in the gold file are scored. Run:

```powershell
python eval/run_eval.py invoice
```
