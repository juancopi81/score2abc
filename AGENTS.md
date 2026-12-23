# Repository Guidelines

## Project Structure & Module Organization

- `main.py` is the entry point for the CLI.
- `score2abc/` contains the Python package code (schemas, CLI, pipeline, and helpers).
- `score2abc/chord_ocr/` holds the chord-OCR backends (Gemini + fixture + cache wrappers), the prompt, normalization, and barline/measure alignment logic.
- `score2abc/chords.py` orchestrates the `extract_chords` pipeline stage and picks a `ChordOCR` backend from `--use-vlm`.
- `score2abc/render.py` deskews/enhances pages, proposes horizontal bands, preserves weak left-side staff preambles, rejects candidates without five long consistently spaced staff lines plus consecutive trailing ruled staves without musical ink, and persists accepted/source numbering plus rejected-candidate diagnostics.
- `score2abc/melody/` holds the MusicXML melody pipeline: `backend.py` defines the `MusicXMLBackend` protocol plus fixture, optional homr, and optional Audiveris backends that power the `extract_musicxml` stage, while `musicxml.py` parses MusicXML into `melody.json` / `events.json`.
- `score2abc/utils/` holds shared logging and timing utilities.
- `scripts/` holds one-off developer utilities (e.g., `record_vlm_fixtures.py`).
- `docs/PROJECT_SPEC.md` contains the end-to-end product specification and planned architecture.
- `docs/FORM_NOTATION.md` defines the shared engraving convention for every new editorial score and presentation-only maintenance of reviewed works. Follow it before handing off a transcription.
- `docs/COLLECTION_EDITION.md` covers the private release catalog, independent playback check, asset selection and verified `latest` link.
- `docs/ROADMAP.md` tracks milestone progress with checkboxes — update it when milestone items ship.
- `CLAUDE.md` is a thin pointer for Claude Code back to this file.
- `pyproject.toml` defines the package metadata and Python version requirement.
- `dataset/` holds the golden PDF sources; filenames follow the documented normalization rules when possible.
- `dataset/ground_truth/` holds labeled events for evaluation (`<slug>.json`).
- `dataset/musicxml/` holds committed MusicXML fixtures (`<slug>.musicxml`) consumed by the `extract_musicxml` stage until a real OMR engine is wired in. If a slug has no fixture, the stage is skipped and the pipeline falls back to stub melody notes; a fixture that fails to parse fails the work item rather than silently falling back.
- `tests/` holds pytest-based unit tests.
- `tests/fixtures/vlm/` holds committed chord-OCR responses so hermetic runs (`use_vlm=False`) and CI never call Gemini.
- `.cache/vlm/` (gitignored) holds live Gemini responses captured by `--use-vlm` runs.

## API transcription with low subscription usage

Agree on the PDFs and total API budget before a live run. Use the existing
`OPENAI_API_KEY` setup. Run the batch once from a terminal and let it finish
unattended. The API runs both the author and independent reader. To preview the
plan locally, add `--dry-run` to the first command.

```sh
uv run python scripts/run_transcription_batch.py --pdf "$PDF" \
  --budget-usd "$AGREED_USD" --output "$NEW_BATCH_DIR"
uv run python scripts/report_transcription_batch.py "$NEW_BATCH_DIR"
```

Repeat `--pdf` for each score. The total budget is split across the scores. The
runner saves the two passes and their usage, stops at the first incomplete pair,
and preserves its artifacts. Give the report an optional `--output` path for a
new Markdown file. To regenerate the November 18 pilot's report offline, pass
`out/collection/api_batch_20261118_v1` to the report command.

Use the saved report for a short summary if requested. Avoid starting Codex
agents for routine progress checks or re-reading model traces. Inspect the
specific saved error or score passage when an exception requires judgment.
Budget, timing, notation and form counts are available locally. Source and
playback adjudication, review desk installation, and human approval are separate
steps. Leave new results in their batch directory until delivery checks pass.

## Build, Test, and Development Commands

- `uv run python main.py ingest dataset dataset/metadata.csv out` runs ingest.
- `uv run python main.py run out` runs the pipeline stubs.
- `uv run python main.py qa out` checks for previews.
- `uv run python main.py review out --open-ui` opens the local ABC correction desk. It saves exact human drafts in `out/<slug>/overrides/review.json`; these are separate from canonical events and experimental truth. See `docs/COLLECTION_WORKFLOW.md`.
- `uv run python main.py export out` writes `out/index.md`.
- `uv run python main.py eval out --ground-truth dataset/ground_truth` runs the evaluation report.
- `uv run python main.py run out --use-vlm` enables the live Gemini chord-OCR path (requires `GEMINI_API_KEY`; see VLM notes below).
- `uv run python main.py run out --slug <slug>` runs only selected manifest entries; repeat `--slug` for multiple works.
- `uv run python main.py run out --musicxml-backend homr --homr-input page|deskewed-page|systems` enables the optional external homr melody-OMR path; homr must be installed separately and is not a project dependency.
- `uv run python main.py run out --musicxml-backend audiveris --audiveris-input page|deskewed-page|systems` enables the optional external Audiveris melody-OMR path; Audiveris must be installed separately and is not a project dependency.
- `uv run python scripts/record_vlm_fixtures.py out --slug <slug>` captures chord-OCR fixtures from a rendered work; add `--band below` when chords are visually placed below the staff.
- `uv run python scripts/build_vlm_melody_prompt_variants.py out --slug <slug> --system <n> --measure <n> --variant all --prompt all` pre-renders spike prompt files and associates each compatible `prompt_id` with an image `variant_id`.
- `uv run python scripts/build_vlm_melody_inputs.py out --slug <slug> --system <n> --key-context strict-visual --overwrite` opts the spike input/inference path into the bounded visual key contract. It scans prior systems for inherited state, accepts only truth-blind initial/system-entry one-flat or two-sharp signatures, applies a confirmed signature only after its system-x boundary, and otherwise fails closed. Metadata remains the default; internal double-bar changes are excluded.
- `uv run python scripts/run_vlm_melody_experiment_batch.py out --slug <slug> --system <n> --measure <n> --variant-id <variant> --prompt-id <prompt> --provider openai --max-calls 0` plans a no-network melody VLM sweep; increase `--max-calls` intentionally for live calls and add `--journal` to snapshot each result.
- `uv run python scripts/journal_vlm_melody_experiment.py out --slug <slug> --system <n> --measure <n> --input-kind <kind> --provider <provider>` snapshots a melody VLM spike after record/eval, including image, prompt, config, fixture, eval result, and replay commands.
- `uv run python scripts/review_vlm_notehead_candidates.py out --slug <slug> --system <n> --measure <n>` starts the spike-only, GT-blind localhost reviewer for confirming cap-24 notehead candidates, adding missing heads, correcting pitches, and recording active review time.
- `uv run python scripts/promote_vlm_notehead_reviews.py out --slug <slug> --system <n> --measure <n>` validates saved reviews and promotes deterministic, GT-free training fixtures under `tests/fixtures/vlm_melody/notehead_reviews/`.
- `uv run python scripts/build_vlm_melody_event_benchmark.py build out --slug <slug> --ground-truth dataset/ground_truth --clef treble --time-signature 3/4 --key-hint "one flat: Bb"` freezes the spike's inference requests before materializing canonical event truth.
- `uv run python scripts/experiments/spike_notehead_patch_templates.py out` reproduces the four-measure leave-one-out local notehead-selector benchmark.
- `uv run python scripts/experiments/spike_anchored_rhythm_parser.py --out-dir out` reproduces the explicit HITL rhythm/rest upper bound from promoted notehead anchors.
- `uv run python scripts/experiments/spike_meter_gap_resolver.py out` retrains the dense selector on promoted systems 1+7 reviews, freezes system-8 predictions, and reproduces the spike-only meter-gap repair gate.
- `uv run python scripts/experiments/freeze_second_score_heldout.py out` creates the one-shot, truth-blind Carrizal system-4 freeze from the S1+S7 model. The checked-out `out/` artifact is already frozen; the command intentionally refuses to overwrite it.
- `uv run python scripts/experiments/evaluate_second_score_heldout.py out --musicxml <path>` verifies the immutable Carrizal freeze, maps its seven automatic crops to eight physical MusicXML measures, and writes or reuses the sealed one-shot evaluation. It refuses changed freeze or truth hashes.
- `uv run python scripts/experiments/evaluate_frozen_third_score_heldout.py <v2-sealed-manifest> --musicxml <path>` verifies the authoritative, truth-blind La Chata system-7 v2 freeze and scores pitch/count metrics only; rhythm/rest remain `not_scored_missing_frozen_context` when time/key metadata is absent. The expected MusicXML path is `out/jaime-llanos_64_la-chata_pasillo_luis-a-calvo/vlm_melody_third_score_heldout/v2/system_007/la_chata_system_007.musicxml`; use `docs/templates/vlm_heldout_crop_mapping.example.json` if the physical-measure count is not seven. Do not run this evaluator before the transcription is finalized.
- `uv run python scripts/experiments/freeze_fourth_score_heldout.py prepare out` prepares the create-once Gato'e Fique system-3 fourth-score gate, including truth-blind visual-key and metadata-rhythm context. The checked-out `out/` artifact is already prepared and frozen; do not rerun it.
- `uv run python scripts/experiments/run_fourth_score_heldout_inference.py <prepared-manifest> --model-dir <model-dir>` replays and freezes a prepared fourth-score gate with a model that must exclude the target score. The sealed Gato'e Fique artifact uses the provenance-refreshed `cross_score_notehead_v1_replay_20260722` model, whose serialized model hash is identical to the historical configuration-C model.
- `uv run python scripts/experiments/evaluate_frozen_fourth_score_heldout.py <sealed-manifest> --musicxml <path>` verifies and scores the six-crop Gato'e Fique gate. The checked-out `out/` artifact is already evaluated as `evaluation_v1`; do not rerun or overwrite it.
- `uv run python scripts/experiments/freeze_fifth_score_heldout.py prepare out` prepares the create-once Coqueteos system-2 fifth-score gate with six automatic crops, provisional `Pasillo -> 3/4` context, and an unknown key. The checked-out `out/` artifact is already prepared, frozen, and evaluated; do not rerun it.
- `uv run python scripts/experiments/triage_frozen_heldout_meter_deficits.py <sealed-manifest>` writes a create-once, truth-blind review sidecar without modifying the frozen predictions. Coqueteos measures 3-5 are flagged for review; this is prioritization evidence, not a transcription result.
- `uv run python scripts/experiments/evaluate_frozen_fifth_score_heldout.py <sealed-manifest> --musicxml <path> --mapping <path>` verifies and scores full note, pitch, onset, duration, rest, measure, and meter metrics for the Coqueteos gate. The checked-out `out/` artifact already contains `evaluation_v1` using the seven-measure whole-measure mapping; do not rerun or overwrite it.
- `uv run python scripts/experiments/build_consumed_cross_score_training_inputs.py out --slug jaime-llanos_22_coqueteos_pasillo_fulgencio-garcia --system 2 --namespace coqueteos_system_002_seg_v2 --expected-measures 7` creates corrected, GT-blind Coqueteos crops and candidate artifacts. `uv run python scripts/experiments/spike_consumed_coqueteos_corrected_replay.py out` then reuses the exact frozen model/context, writes prediction and meter-triage sidecars before opening consumed MusicXML, and compares the seven-crop replay with the sealed six-crop baseline. Both outputs are consumed postmortems, not heldout claims.
- `uv run python scripts/experiments/prepare_consumed_cross_score_proposals.py out --mapping <corrected-mapping.json> --consumption-mapping <consumption-mapping.json>` creates a review-only candidate assignment queue for any contiguous one-to-one corrected consumed system. The checked-out Coqueteos queue remains `eligible_for_training=false` until its pixel coordinates are visually adjudicated.
- `uv run python scripts/experiments/materialize_consumed_human_candidate_review.py out --decision-fixture <path>` validates a complete human candidate partition, including deterministic centers derived from hollow-head rim candidates, freezes it as consumed spike-training evidence, and renders a human-versus-automatic comparison overlay.
- `uv run python scripts/experiments/spike_consumed_hollow_notehead_proposals.py` reproduces the GT-free hollow-notehead center proposer over 22 consumed reviewed measures from its committed SHA256-pinned fixture bundle. It pairs diagonal rim candidates, checks closed or strongly supported open contours, writes review overlays, and opens review truth only after proposals are fixed. This is consumed evidence and must pass an unseen-score gate before candidate-pipeline integration.
- `uv run python scripts/experiments/freeze_hollow_notehead_unseen_gate.py out` creates the one-shot, truth-blind Chispazo system-4 hollow-notehead morphology gate. It requires the committed target preregistration and seals eight ordered raw/candidate/proposal records under `out/<slug>/vlm_melody_hollow_notehead_gate/v1/system_004/frozen/`; do not rerun it.
- `uv run python scripts/experiments/review_hollow_notehead_unseen_gate.py <sealed-manifest>` starts the raw-image-only localhost reviewer for that gate. The browser receives no automatic candidate or proposal data. Finalizing a measure writes create-once hollow-notehead centers under the freeze's `review/human_truth/` directory.
- `uv run python scripts/experiments/evaluate_hollow_notehead_unseen_gate.py <sealed-manifest>` verifies the freeze and all eight create-once reviews, then scores baseline candidate coverage separately from frozen hollow-rule recovery. Chispazo system 4 contains two reviewed hollow heads, both already covered by baseline candidates; the frozen rule emits no proposals, so the gate is completed but does not promote the rule.
- `uv run python scripts/experiments/build_cross_score_error_breakdown.py` builds a create-once diagnostic from portable, SHA256-pinned copies of the Carrizal, La Chata, Gato'e Fique, and Coqueteos independent-score reports. It joins parallel sections by crop identity, validates exact target/measure coverage, excludes confounded or ambiguous stages from downstream ranking, keeps unsupported rhythm fields explicit, and currently selects pitch/key mapping as the next engineering target. It does not rerun inference or open MusicXML.
- `uv run python scripts/experiments/prepare_cross_score_pitch_mapping_fixture.py out` reproduces the portable consumed pitch-mapping fixture from the four existing score evaluations; the committed fixture already exists and the command refuses to overwrite it. `uv run python scripts/experiments/spike_cross_score_pitch_mapping.py` seals five fixed-localization pitch lanes before opening truth. The v2 consumed report promotes only automatic key state to a future independent gate; local common-shift staff tracking adds no pitch matches and remains out of runtime.
- `uv run python scripts/experiments/freeze_independent_key_state_gates.py out` prepares the two preregistered truth-blind automatic-key gates: Estrella del Caribe system 3 with an initial key read from system 1, and Sobre el Humo system 7 with a double-bar key change. The checked-out `out/` artifacts are already prepared and sealed; do not rerun or overwrite them.
- `uv run python scripts/experiments/run_independent_key_state_gate.py <prepared-manifest>` runs the score-disjoint selector once, freezes no-key and automatic-key pitch lanes with identical candidate IDs/coordinates/counts, and seals all provenance before transcription. Use the provenance-refreshed default model. The two existing gates are already frozen and evaluated; do not rerun them.
- `uv run python scripts/experiments/evaluate_consumed_key_detector_repair.py out` reproduces the consumed Sobre el Humo postmortem after the independent gate has been evaluated. It verifies the original seal, replays the repaired two-sharp detector state over the same candidate IDs/coordinates, and writes create-once evidence without modifying the frozen gate. This is model-selection evidence, not a new heldout claim.
- `uv run python scripts/experiments/evaluate_independent_key_state_gates.py out` verifies both sealed independent-key gates before opening either human MusicXML, applies the fixed post-transcription note-span mappings, and writes the create-once paired-lane evaluation under `out/vlm_melody_independent_key_gate_evaluation/v1/`. The checked-out artifact already exists; do not rerun or overwrite it.
- `uv run python scripts/experiments/freeze_independent_key_state_gates.py out --case chispazo_internal_change_s3` prepares the later truth-blind Chispazo system-3 internal-change challenge. `uv run python scripts/experiments/run_independent_key_state_gate.py <prepared-manifest>` freezes one selector pass plus stateful no-key/diagnostic-key lanes. The checked-out artifact is already frozen; do not rerun it. `uv run python scripts/experiments/evaluate_chispazo_internal_key_gate.py out` verifies the seal, preserves the post-transcription 8-crop/9-measure mapping, and reproduces the create-once `10 -> 14` exact-pitch diagnostic gain. The strict detector returned `unknown`, so the supported `-2` diagnostic remains non-promotable and out of runtime.
- `uv run python scripts/experiments/freeze_independent_key_state_gates.py out/local_restricted --case alcira_system_entry_change_s6` prepares the new-PDF Alcira system-6 key-change gate. Its local artifact is already frozen with six crops, 18 selected anchors, a strict automatic two-sharp state, and a stateful event at x=328; do not rerun or overwrite it. `uv run python scripts/experiments/evaluate_alcira_independent_key_gate.py out/local_restricted` verifies the seal before opening the six-measure MusicXML and reproduces the create-once `11 -> 16` exact-pitch gain. The local evaluation already exists; do not rerun or overwrite it.
- `uv run python scripts/experiments/evaluate_consumed_chispazo_key_detector_repair.py out` verifies the repaired 112-system detector report plus the immutable Chispazo seal, rebuilds the stateful `-2` lane from the now-strict detector event, and proves it is identical to the frozen diagnostic lane across all 27 selected anchors. The checked-out `out/` report already exists; do not overwrite it. This is consumed model-selection evidence, not a new heldout claim.
- `uv run python scripts/experiments/spike_consumed_polyphonic_pitch_repair.py <inference.jsonl> <truth.jsonl> <evaluation-report.json> <model.json> --context-hints <hints.json> --output-dir <new-dir>` reproduces a create-once consumed postmortem for frozen/external key context, chord-aware scoring, and diagnostic recovery variants.
- `uv run python scripts/experiments/spike_consumed_chord_recovery_regression.py --out-dir out --output-dir <new-dir>` audits the same fixed recovery variants against consumed Aviador and Carrizal candidate labels. It is in-sample regression evidence, not an accuracy claim.
- `uv run python scripts/experiments/spike_consumed_edge_safe_dyad_recovery.py out --output-dir <new-dir>` reproduces the fixed leading-edge-safe, stem-supported dyad recovery over consumed Alcira and La Chata evidence, then checks Aviador/Carrizal candidate regressions. The rule remains outside runtime until a separately frozen unseen polyphonic system passes.
- `uv run python scripts/experiments/freeze_independent_dyad_recovery_gate.py out/local_restricted` prepares the create-once No lo Creas system-8 dyad gate from eleven automatic crops. The checked-out local artifact is already prepared and frozen; do not rerun or overwrite it.
- `uv run python scripts/experiments/run_independent_dyad_recovery_gate.py <prepared-manifest> --model-dir out/vlm_melody_consumed_training/cross_score_notehead_v1_replay_20260722` replays the score-disjoint selector, seals an unchanged baseline lane plus the fixed additive dyad lane, and forbids target truth before both lanes are frozen. The existing freeze adds two companions, both in automatic crop 1; this is a prediction count, not an accuracy result.
- `uv run python scripts/experiments/evaluate_independent_dyad_recovery_gate.py <sealed-manifest> --musicxml <path> [--mapping <path>]` verifies every frozen hash before opening the No lo Creas transcription, then scores note count, natural diatonic staff position, and onset-group chord sizes. The checked-out `evaluation_v1` is preserved but superseded for interpretation by `evaluation_v2_mapping_erratum`, because the first physical measure's correct frozen note-span split is `6 + 6`, not `9 + 3`. Corrected scoring preserves the note-count F1 gain but leaves exact staff-position and chord-size matches unchanged, so the one-companion rule remains spike-only. Do not rerun or overwrite either evaluation. Key, meter, rhythm, duration, and rests remain explicitly unsupported.
- `uv run python scripts/experiments/supersede_independent_dyad_mapping_erratum.py <sealed-manifest> --prior-evaluation <evaluation-v1-manifest> --mapping <path>` verifies and records a mapping-only correction without modifying the frozen lanes or `evaluation_v1`. The checked-out No lo Creas erratum already exists; do not rerun it.
- `uv run python scripts/experiments/spike_consumed_multihead_chord_recovery.py out --output-dir <new-dir>` reproduces the eight-arm consumed selection sweep for bounded, stem-aware recovery of up to two companion heads per existing onset group. The checked-out `out/vlm_melody_consumed_training/multihead_chord_recovery_v1/` report already exists; do not overwrite it. Its selected rule improves corrected No lo Creas pitch and chord structure while preserving the consumed development/regression sets, but remains outside runtime until a genuinely unseen polyphonic score passes a frozen gate.
- `uv run python scripts/experiments/freeze_independent_multihead_recovery_gate.py out/local_restricted` prepares the create-once A medio palo system-7 gate with seven physical crops and unknown key/meter context. `uv run python scripts/experiments/run_independent_multihead_recovery_gate.py <prepared-manifest> --model-dir out/vlm_melody_consumed_training/cross_score_notehead_v1_replay_20260722` freezes an unchanged score-disjoint baseline plus the exact selected multi-head recovery lane. The existing local artifact is already frozen with 13 added companions and status `frozen_awaiting_truth`; do not rerun or overwrite it. Its independent MusicXML belongs at `out/local_restricted/jaime-llanos_7_a-medio-palo_pasillo_m-garavito-w/vlm_melody_independent_multihead_recovery_gate/v1/system_007/a_medio_palo_system_007.musicxml`. The rule remains outside runtime until a seal-verifying evaluator scores that transcription.
- `uv run python scripts/experiments/evaluate_independent_multihead_recovery_gate.py <sealed-manifest> --musicxml <path> [--mapping <path>]` verifies every A medio palo freeze hash before opening the transcription, then scores note count, natural-diatonic staff position, and onset-group chord sizes. The existing create-once `evaluation_v1` raises note-count F1 `0.763636 -> 1.0`, exact staff-position matches `13 -> 24`, and exact chord-size matches `0 -> 13`; do not rerun or overwrite it. The additive rule passes for opt-in spike integration, while default runtime promotion remains blocked by onset grouping (`21` frozen groups versus `17` truth groups) and unsupported key/meter/rhythm/rest evaluation.
- `uv run python scripts/experiments/run_third_score_heldout_inference.py <prepared-manifest> --model-dir <model-dir> --inference-dirname <new-name> --multihead-recovery --sparse-dyad-repair --no-freeze` materializes the passed multi-head rule plus the independently validated dotted-hollow replacement as chained spike-only sidecars. The sparse lane consumes the hash-pinned multi-head candidate lane and replays the exact v3 rule during verification. Baseline `predictions.jsonl` and canonical inference remain unchanged; optional runs cannot use the canonical freezer. Omit `--sparse-dyad-repair` to materialize only the additive multi-head sidecar.
- `uv run python scripts/experiments/materialize_repaired_full_event_sidecar.py <inference-dir> --model-dir <model-dir>` verifies both opt-in recovery lanes, composes their exact repaired candidates with bounded pitch/key plus rhythm/rest/meter inference, and writes a create-once `repaired_full_event_v1/` sidecar. It preserves canonical predictions byte-for-byte and fails closed without expected meter context or when meter completion would require request-only fabricated rests.
- `uv run python scripts/experiments/materialize_repaired_full_event_sidecar_v2.py <inference-dir> --model-dir <model-dir>` writes the additive `repaired_full_event_v2/` sidecar. It replays v1 for ordinary measures and applies three-beat duration/rest suppression only to the hash-pinned accepted sparse dotted-half dyad. It pins sparse diagnostics and all v1/v2 implementations, verifies any existing v1 sidecar remains byte-for-byte unchanged, and retains the all-measures meter-valid publication gate.
- `uv run python scripts/experiments/freeze_independent_full_event_gate.py out/local_restricted` prepares the fixed Tío Clímaco system-7 fresh full-event gate with eight automatic crops plus pre-transcription `3/4` and one-flat metadata. `uv run python scripts/experiments/run_third_score_heldout_inference.py <prepared-manifest> --model-dir <model-dir> --inference-dirname full_event_inference_v1 --multihead-recovery --sparse-dyad-repair --no-freeze` materializes its candidate lanes. The existing local v1 run is a pre-truth negative: the full-event materializer rejects automatic measures 1 and 3 because they require request-only meter completion, so no repaired sidecar or final seal exists. Do not add MusicXML to this namespace or represent it as evaluated heldout evidence.
- `uv run python scripts/experiments/seal_independent_full_event_gate.py <repaired-full-event-sidecar> --model-dir <model-dir>` is the create-once final seal for the preregistered Tío Clímaco gate only. It snapshots the prepared, baseline, multi-head, sparse, repaired-event, and model manifests before target MusicXML is allowed. Tío failed before this step, so the sealer must not be run there or reused for another score; the next fresh gate needs its own target contract.
- `uv run python scripts/experiments/evaluate_consumed_repaired_full_event_sidecar.py <sidecar-dir> --truth-snapshot <truth.jsonl> --mapping <crop-mapping.json> --output-dir <new-dir>` verifies every sidecar/baseline pin before opening consumed truth, requires an explicit physical-measure mapping, then scores baseline and repaired full events with meter validity reported separately. Its output is consumed postmortem evidence only and cannot support heldout or runtime-promotion claims.
- `uv run python scripts/experiments/spike_consumed_sparse_stem_dyad_repair.py out --output-dir <new-dir>` reproduces the consumed dotted-hollow dyad postmortem. The selected v3 rule requires a shared-stem head pair plus two weak right-side augmentation-dot candidates and rejects additional leading-edge onset evidence. It repairs only A medio palo measures 3, 5, and 7 across the checked Alcira, La Chata, No lo Creas, and A medio evidence. Its later independent Desde Lejos gate passes, but the rule remains outside default runtime pending bounded opt-in integration.
- `uv run python scripts/experiments/spike_consumed_sparse_dyad_duration_evidence.py out --output-dir <new-dir>` reproduces the consumed written-duration gate for the accepted sparse-dyad pattern. It verifies three A medio palo measures plus the independently reviewed Desde Lejos measure as two-head, one-onset dotted halves with written duration three beats, distinguishes Desde's cross-bar tie from its visible duration, and leaves all 37 non-accepted sparse decisions unchanged. This supports only the opt-in full-event v2; it does not modify v1 artifacts or support runtime promotion.
- `uv run python scripts/experiments/freeze_independent_sparse_dyad_repair_gate.py out/local_restricted` prepares the create-once Desde Lejos system-7 dotted-hollow gate with ten automatic crops and unknown key/meter context. `uv run python scripts/experiments/run_independent_sparse_dyad_repair_gate.py <prepared-manifest> --model-dir out/vlm_melody_consumed_training/cross_score_notehead_v1_replay_20260722` freezes the fixed multi-head comparison lane plus the exact v3 replacement lane before truth. The existing local artifact is already frozen and evaluated; do not rerun or overwrite its preparation, inference, freeze, or `evaluation_v1`.
- `uv run python scripts/experiments/evaluate_independent_sparse_dyad_repair_gate.py <sealed-manifest> --musicxml <path> --raw-review <path> [--mapping <path>]` verifies every frozen hash and replays the fixed rule before opening the raw-only review or MusicXML. The create-once Desde Lejos `evaluation_v1` confirms the two proposed hollow heads and one frozen dot pair, changes automatic measure 2 from false staff positions `[-5,-5]` in two singleton groups to exact `[2,4]` in one dyad group, and improves whole-system exact staff positions `9 -> 11`, chord-size matches `8 -> 9`, and exact-structure crops `2 -> 3` with unchanged note count. Do not rerun or overwrite it.
- `uv run python scripts/experiments/spike_consumed_key_state_detector.py --input-dir <measure-crops> --out-dir <new-dir>` detects conservative explicit one-sharp changes after double bars, writes overlays plus stateful `context_hints.json`, and otherwise fails closed as inherited/unknown.
- `uv run python scripts/experiments/spike_consumed_key_signature_detector.py --event 'PATH|initial|1|NAME' --expected-fifths NAME=-1 --change-scan-dir <measure-dir> --out-dir <new-dir>` reproduces the consumed initial/change key-signature detector for sharps, flats, and multiple accidentals. Repeat `--event`, `--expected-fifths`, and `--change-scan-dir`; use `NAME=none` for labeled negative controls.
- `uv run python scripts/experiments/scan_consumed_internal_key_changes.py <system.png> [<system.png> ...] --out-dir <new-dir>` scans full systems for internal double-bar key changes while retaining full-system staff geometry. Its overlays are consumed extraction/debugging evidence; only validated internal patterns emit fifths, while ordinary left-edge hypotheses and unresolved prefixes remain suppressed.
- `uv run python scripts/experiments/spike_consumed_visual_key_pitch_replay.py --detector-report <expanded-report.json> --context-hints <evaluation-labels.json> --inference <inference.jsonl> --model <model.json> --truth <truth.jsonl> --output-dir <new-dir>` scopes expanded key-signature events to the inference work, persists baseline and automatic visual-key predictions before opening consumed truth, then measures the pitch-only gain with identical candidate selection. Use `--slug <slug>` only when inference rows do not carry one unambiguous work slug.
- `uv run python scripts/experiments/apply_vlm_melody_key_correction.py <inference.jsonl> --key-event 1=2 --output-dir <new-dir>` applies an explicit human-reviewed key signature without rerunning notehead selection. Repeat `--key-event START_MEASURE=FIFTHS` for later key changes; output is create-once and hard-fails if candidate IDs, coordinates, counts, or note rhythm change.
- `uv run python scripts/experiments/spike_consumed_onset_group_selector.py --out-dir out --output-dir <new-dir> --overlays` reproduces the rejected work-disjoint onset-group filter and its La Chata count-only audit.
- `uv run python scripts/experiments/spike_consumed_meter_deficit_validator.py --out-dir out --output-dir <new-dir> --overlays` reproduces the non-mutating review-triage signal that flags visual meter deficits. Its consumed gate passes, but La Chata generalization does not, so it must not delete notes or enter runtime yet.
- `uv run python scripts/debug_barlines.py out --slug <slug>` renders detected barlines over system crops for chord alignment debugging.
- `uv lock` updates the lockfile when dependencies change.
- `uv sync` installs dependencies from the lockfile.
- `uv sync --extra test` installs the test dependencies.
- `uv sync --extra vlm` installs the live Gemini backend dependency (`google-genai`).
- `uv run pytest` runs the test suite.
- `uv add <package>` adds a dependency and refreshes the lockfile.

## Coding Style & Naming Conventions

- Language: Python 3.11+ (per `pyproject.toml`).
- Indentation: 4 spaces, PEP 8 conventions.
- Naming: `snake_case` for functions/variables, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants.
- Formatting: `black` (line length 100).
- Linting: `ruff` (rules: E, F, I, B; line length 100).

## Testing Guidelines

- Tests live in `tests/` with files named `test_*.py`.
- Use pytest conventions (fixtures, asserts).
- Local quality checks:
  - `uv sync --extra dev`
  - `uv run ruff check .`
  - `uv run black --check .`
  - `uv run pytest`

## Commit & Pull Request Guidelines

- Use Conventional Commits: `<type>: <description>` (scope optional).
- Allowed types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `build`, `ci`.
- Examples: `feat: add CLI skeleton`, `docs: add roadmap`, `chore: initial commit`.
- For PRs, include: summary, related issue (if any), and notes on how to validate changes.

## VLM Chord OCR (Gemini)

- Default pipeline runs remain hermetic: `score2abc run` uses `FixtureChordOCR(tests/fixtures/vlm/)` to replay committed fixtures and never calls the network. Missing fixtures are logged and treated as empty detections.
- To exercise the live path, install the optional extra and export your Gemini key (free tier is enough for small fixture-recording runs, but it is rate-limited):
  ```
  uv sync --extra vlm
  export GEMINI_API_KEY=...   # from https://aistudio.google.com/apikey
  uv run python main.py run out --use-vlm
  ```
- Live responses land in `.cache/vlm/` (gitignored). Promote an entry to a committed fixture by copying it into `tests/fixtures/vlm/` — the filename is the SHA256-based fixture key and is stable across machines.
- Re-record fixtures after a chord-crop, prompt, or model change:
  ```
  uv run python scripts/record_vlm_fixtures.py out --slug <slug>
  uv run python scripts/record_vlm_fixtures.py out --slug <slug> --band below
  ```
- `--band below` is useful when chords are visually placed below the staff and avoids spending Gemini calls on above-staff crops. Pass `--band above` to record only above-staff crops; the default `--band both` preserves the previous behavior. Pass `--force` to overwrite existing fixtures, `--model` to override the Gemini model, and repeat `--slug` to target multiple works.
- To inspect current measure-alignment limits, render detected barlines over system crops:
  ```
  uv run python scripts/debug_barlines.py out --slug <slug>
  ```

## Agent-Specific Notes

- Keep this guide updated as the CLI, pipeline stages, and test suite are introduced.
- When you add new directories (e.g., `score2abc/`, `scripts/`, `configs/`), document their roles here.
