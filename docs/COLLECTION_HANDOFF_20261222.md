# A Puño y Letra · Collection handoff · 22 December 2026

The Rumichaca pilot and editorial review are complete. The next decision is
how to produce playable drafts across the collection while keeping uncertain
readings easy to hear, inspect and approve. Start with a planning discussion.

## Where the work stands

For local planning, read `out/collection/handoff_20261222_v1/LOCAL.md` for
the listening examples, cost assumptions and open decisions. Its companion
`queue.json` lists catalog IDs by status, PDF hashes, desk revisions and batch
paths. These files live in the original checkout under Git-ignored `out/`.
A fresh clone contains the workflow and the dated summary below.

| Status | Works | Next action |
| --- | ---: | --- |
| Musician-approved | 7 | Preserve editions and history. |
| Desk drafts | 15 | Continue [human review](REVIEW_PLAN_20261118.md), starting with La Chata, Estrella del Caribe and Celina. |
| Both model passes complete outside the desk | 6 | Check source and playback before proposing installation as drafts. |
| No desk save or completed December pair | 67 | Candidates for new transcription. Some have earlier experiments. |
| Unavailable | 5 | Missing 37, 38, 44. Unresolved 99 and 100. |

The 95 available works cover 96 pages. The six completed pairs are 9 Anticompás,
17 Bola roja, 18 Cali Bello, 21 Como pa desenguayabar, 27 Dolores and 29 Ecos
de Santander. Anticompás also has an interrupted duplicate. Before selecting
work, check the dated list against `out/*/overrides/review.json` and subsequent
batches by catalog ID and PDF hash. In batch output `reviewed` means a second
model pass. Use the desk to check musician approval.

## How to work

1. **Read the manuscript.** Save a complete playable ABC early, with a row-to-bar
   map and an explicit route. Include every voice, ending, hold and visible
   harmony. For uncertain choices log the bar, evidence, alternative, musical
   reasoning, confidence and approval status.
2. **Review every row independently.** Save each pass before revising it. For
   a blind comparison, withhold reference scores, known errors and prior results
   from the readers until the drafts are fixed.
3. **Listen to the ABC.** Check the melody alone and with harmony. For a blind
   check, give the listener anonymous audio only. Map timed observations back
   to the written bar and visit. Audition alternatives at equal tempo, check
   the scan and playback events, and document what changed and why.
4. **Verify delivery.** Compare actual playback with every repeat, casilla,
   jump and final stop. Check rendering and exact save, reopen and export in a
   disposable copy. Protect existing edits with revision and file hash checks.

Follow the [editorial protocol and listening pass](EDITORIAL_TRANSCRIPTION_PROTOCOL.md)
and [chord and return conventions](FORM_NOTATION.md). For a single ambiguously
placed chord prefer beat one, even over a rest. Honor clear later changes, expand
harmony dittos and leave blank bars unlabelled. Leave accompaniment patterns to
the player. If only D.C. is legible, return to the beginning including the intro,
skip internal repeats, take the ending that leads forward and finish once.
Clear source directions and approved exceptions take precedence.

## Rumichaca · catalog 86

The December 21 subscription pilot revisited a familiar score.
Fresh readers received limited inputs in a shared workspace. The coordinator
knew previous results. These figures measure agreement with the **revision 10**
edition on one piece. The separate V4 source audit covers notes in 18 of 45 bars.

| Pass against revision 10 | Note F1 | Chord F1 | Exact bars | Played bars |
| --- | ---: | ---: | ---: | ---: |
| First reading | 96.66% | 83.15% | 32/45 | 116 |
| Visual review | 100% | 88.64% | 40/45 | 116 |
| Listening and guided follow-up | 100% | 88.64% | 40/45 | 116 |

Visual review fixed six pitches, an extra attack and two A7 placements.
Listening found no further correction on this already reviewed draft. Its value
on first drafts and harder music remains open. The earlier Astra 6.2 API result
also matched 40/45 bars against revision 10, with a different performance route.

The December 22 approval covers five chord readings and retains the existing
D.C. **Revision 11 is the current performing reference.** Bar 1 is unlabelled,
bar 6 has C7 from the opening rest, and bars 30–32 have F. The suffix after
D.C. might read “todo”. There is no clear Fine at bar 28.
The approved order is **1–29 → 2–28 → 30–45 twice → 1–28 → 30–45**.
The second casilla leads into B. That gives 132 visits and 570 melody attacks.

Both later pilot drafts now match all 45 written bars, 194 notes, 3 rests and
43 chord labels of revision 11. They still omit the final 16 visits. This is
a check after adjudication. Keep the [original benchmark and new reference](COLLECTION_WORKFLOW.md)
separate. Never use the pilot's shorter ABC as the approved edition. See
`out/collection/rumichaca_r11_20261222_v1/decisions.json` for the five decisions.

## Which recording to use

The private handoff's `listening/` directory contains the pilot player, two
recordings and the experimental synthesizer. The regular score2abc review
desk uses its own playback sounds.

| Local file | What it plays |
| --- | --- |
| `Listen.html` | Compare the three pilot drafts and revision 10. The Sound menu offers Dry study, Melody alone and Plucked strings. |
| `Plucked strings.wav` | Final pilot draft at 120 BPM. The 116th visit ends at bar 28. |
| `Rumichaca-r11.m4a` | Approved revision 11 with the original tempo changes and full 132 visits through bar 45. |

Use the dry melody and written chords to check the transcription. The plucked
version adds bass, rhythmic accompaniment, accents and room sound for musical
listening. These are arrangement choices. The interactive player's historical
reference predates the new approval, so use the separate revision 11 recording
to hear the adopted ending.

## Next decision

Assess the six completed pairs before commissioning duplicate work. Compare
a small varied pilot with a wider rollout. Measure corrections by pass, route
errors, time spent on musician review and cost per usable draft. The existing
[batch runner](../scripts/run_transcription_batch.py) covers the author and
visual reader. Independent listening remains a separate experiment. Follow
[AGENTS.md](../AGENTS.md) for run planning and the
[offline reporter](../scripts/report_transcription_batch.py) for saved usage.
