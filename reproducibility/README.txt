Frozen core prompt and local checkpoint configuration archive

Scope: five textual task templates used by the primary benchmark and SAVC,
and configuration-file snapshots for all twelve local target VLMs.
This directory is prepared locally; no remote repository upload has occurred.

prompts/*.txt preserves the exact UTF-8 template strings, including whitespace
and final newlines, verified against the pre-existing prompt_inventory.csv.
{{METADATA_JSON}} and {{COUNTERFACTUAL_METADATA_JSON}} are dynamic placeholders.
Metadata is serialized in the original dataset schema; placeholder replacement
does not add an exemplar, system instruction, or image-token string.
Image transport and model chat wrappers are separate from these task templates.

The benchmark I-Only prompt omits the metadata block and changes checklist
item 6 to Overall Consistency; it still emits FINAL ANSWER and VISUAL VERDICT.
SAVC Stage 1 uses its own independent visual prompt and emits VISUAL VERDICT
and VISUAL CONFIDENCE. It is not the original benchmark I-Only prompt.
SAVC counterfactual inference uses the benchmark metadata prompt with flagged
metadata values replaced by Unknown. The orchestrator receives metadata only.

For exact rendering, run render_prompt.py TEMPLATE --metadata metadata.json.
The metadata file must contain the exact desired serialization, including
its intended trailing newline policy. Image-only templates need no metadata.
This helper makes no model or network calls.

local_checkpoint_manifest.csv preserves recorded server paths and names,
configuration hashes, backends and dtypes. checkpoint_configs/ contains the
38 configuration files whose SHA-256 matches the historical audit. These
hashes identify configuration files, not model weights. Hugging Face commit
revisions and full weight-shard hashes were not recorded and are not invented.
No checkpoint weights, credentials, or patient-specific metadata are included.

This core archive does not assert that all ablation prompt wordings or image-
generation prompts are represented by these five templates. Their dedicated
experiment packages retain the corresponding source/configuration records.
