# Evaluate an editorial reading

Start with a question. A playable score, a close match to another edition
and a faithful reading of the manuscript are three different claims.

## Check a new score offline

```sh
uv run python scripts/evaluate_complete_scores.py validate draft.abc
uv run python main.py compare reference.abc draft.abc
uv run python scripts/check_score_coverage_form.py check draft.abc manuscript.pdf --contract map.json --output-dir out/check-01
```

- The validator checks notation, meter and playback structure.
- The comparison aligns written bars and compares notes, ties, visible rests,
  chords and meter. It also compares the numerical playback route. A score
  can agree on every written bar and still omit a return. Tempo, dynamics
  and interpretation require separate checking.
- The coverage checker binds a PDF and ABC to an explicit map of manuscript
  bars and expected visits. See `scripts/check_score_coverage_form.py` and
  `tests/test_score_coverage_form.py` for the contract. Without that map,
  the checker reports gaps as `not_checked`.
- Use [study audio](EDITORIAL_TRANSCRIPTION_PROTOCOL.md#listening-pass)
  and the [site check](COLLECTION_EDITION.md) before delivery.

## Compare models

Use distinct trial IDs. Record the source hash, prompt versions, model and
effort, reader conditions, time, usage and any repairs. Decide whether the
book is visible before the trial. In a blind trial withhold prior scores,
adjudications, labels and known problems until all candidate readings are
fixed. Compare equivalent conditions and report failures and missing coverage.

The configurable harness in `score2abc/score_eval*.py` keeps generation
separate from grading. `scripts/evaluate_complete_scores.py self-test NEW_DIR`
runs synthetic controls. Its `config`, `prepare` and `report` commands handle
versioned comparisons. `scripts/build_model_comparison_dashboard.py REPORT OUTPUT`
renders the results offline. The separate `scripts/build_eval_dashboard.py`
shows reference evidence. `scripts/run_complete_score_eval.py` is for
explicitly authorized controlled model trials.

### A Puño y Letra references

`out/eval/references/` holds private freezes. Run
`uv run python scripts/freeze_reviewed_references.py verify PATH` on each.
For a new comparison with Rumichaca use `rumichaca_r11_20261222_v1`.
Revision 11 has 45 written bars and 132 performed visits. Its approved order
is 1–29, 2–28, 30–45 twice, 1–28, then 30–45. Keep revision 10 in
`reviewed_six_20261028_v1` for historical comparisons. Gato has a separate
`gato_reviewed_20261106_v1` freeze.

The versioned V4 source-note audit covers 122 of 312 source bars across
the original six works. Only explicitly audited positions support source
accuracy claims. Neither later drafts nor musician approval expand that
mask. Preserve earlier labels, model reports and code identities.

## Research archive

Local Git checkpoint `a4140a7` preserves the former recognition pipeline,
optical recognition backends, notehead and VLM studies, dated handoffs,
experiments, dashboards, fixtures and their tests. Inspect a record with
`git show a4140a7:docs/COLLECTION_HANDOFF_20261222.md` or list the original
scripts with `git ls-tree -r --name-only a4140a7 scripts`. For reproduction
use an isolated checkout and separate output. The checkpoint covers tracked
code and evidence. Private packets, approvals and recordings remain local.

`docs/eval/` and the source-label manifests preserve historical measurements.
The [November Rumichaca report](ASTRA62_API_RUMICHACA_PILOT.md) remains
available to the desk backup reader. It describes revision 10.
