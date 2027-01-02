# Hindi-English corpus collection

The isolated `nova-original-brain` CI workflow now collects a bounded first batch of English and Hindi Wikipedia article candidates.

## Controls
- Uses Wikimedia's per-page Attribution API; unknown or unsupported licences are skipped.
- Pins source URLs to the exact fetched revision using `oldid`.
- Stores every fetched record as `pending` in the curation inbox.
- Uploads a 30-day GitHub Actions artifact named `nova-hindi-english-pending-corpus` containing `pending-candidates.jsonl` and `summary.json`.
- Does not approve records, create a train/eval split, train a model, create a checkpoint, or change production.

Review requirements: inspect the actual article text, revision, imported-text notices and attribution. Only after review may a record be approved and assigned explicitly to train or eval. A source URL must not appear in both splits.

Wikimedia article text is commonly CC BY-SA, but licensing varies and the source-specific licence must be retained. See the Wikimedia Attribution Framework and API access policy before reuse.
