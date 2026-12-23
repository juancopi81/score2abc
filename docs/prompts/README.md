# Versioned assisted review instructions

These instructions apply to the independent reader on either execution backend.
They do not change the author, source tools, validator, evaluator, or frozen truth.
The runner already seals the complete task's `prompt_template_sha256` and the
candidate-appended `prompt_sha256`; no new runtime dependency is needed.

- `assisted_review_v1.txt` preserves the generic reader instructions from the
  original Aviador subscription/API tasks. Scope and time allowance are separate.
- `assisted_review_v2.txt` adds visual comparison of ambiguous accidentals,
  source-bounded musical context, and explicit separation of visible evidence,
  editorial inference, alternatives, and uncertainty. This is a development
  change motivated by an adjudicated error, not a demonstrated accuracy gain.
- `versions.json` records content hashes and provenance. Once used in a scored
  run, retain these versions unchanged and add a new version for later edits.
  Its status describes version creation; later measured outcomes are recorded in
  the separate experiment summaries, without rewriting that history.

To compose a task, use the same source-scope paragraph as the comparison run,
then the selected generic instructions, then the same time-allowance paragraph.
Pass the resulting file to `prepare --prompt` for a reviewed stage, or to
`pair --review-prompt`. Both API and subscription accept the same composed file.
The version is selected explicitly: old sealed packets and historical tasks
retain their old instructions. For new collection reviews, use v2.

The [research archive](../EVALUATION.md#research-archive) retains the pilot tasks and findings.
