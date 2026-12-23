"use strict";

const $ = id => document.getElementById(id);
const desk = {data: null, work: null, dirty: false, rendering: null, audio: null,
  oscillators: [], audioEvents: [], chordEvents: [], symbols: [], reviewMs: 0, lastTick: Date.now(),
  lastAction: Date.now(), renderTimer: null, loading: false,
  visualEvents: [], runningVisualEvents: [], selectedSourceIndex: null,
  playbackFrame: null, playbackStart: 0, playbackEnd: 0, playbackRevision: 0,
  highlighted: new Set(), followIndex: null, playing: false, playbackValid: false,
  scoreBpm: 120, tempoOverride: null, playbackRate: 1};

function message(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}

function workPath() { return `/api/work/${encodeURIComponent(desk.work.slug)}`; }
function canRender() { return typeof abc2svg !== "undefined" && desk.data?.renderer_available; }

function updatePlaybackControls() {
  const disabled = !desk.playbackValid || desk.loading || desk.playing ||
    $("bpm").getAttribute("aria-invalid") === "true";
  $("play").disabled = disabled;
  $("play-from-here").disabled = disabled || !Number.isInteger(desk.selectedSourceIndex) ||
    !desk.visualEvents.some(event => event.index === desk.selectedSourceIndex);
}

function clearPlaybackSelection() {
  desk.selectedSourceIndex = null;
  $("notation").querySelectorAll(".selected").forEach(node => node.classList.remove("selected"));
}

function revealEditorSelection(editor, start) {
  const computed = window.getComputedStyle(editor), probe = document.createElement("textarea");
  for (const property of ["font", "lineHeight", "letterSpacing", "padding", "border", "boxSizing",
    "tabSize", "whiteSpace", "overflowWrap", "wordBreak"]) probe.style[property] = computed[property];
  Object.assign(probe.style, {position: "fixed", visibility: "hidden", top: "0", left: "0",
    width: `${editor.getBoundingClientRect().width}px`, height: "0", minHeight: "0", maxHeight: "none",
    resize: "none", overflowY: editor.scrollHeight > editor.clientHeight ? "scroll" : "hidden"});
  probe.wrap = editor.wrap;
  probe.value = editor.value.slice(0, start + 1);
  document.body.appendChild(probe);
  const caret = probe.scrollHeight - parseFloat(computed.paddingBottom) - parseFloat(computed.lineHeight) / 2;
  probe.remove();
  editor.scrollTop = Math.max(0, caret - editor.clientHeight / 2);
}

function setBusy(busy) {
  desk.loading = busy;
  for (const id of ["abc", "unresolved", "review-notes", "save", "bpm", "reset-tempo"]) $(id).disabled = busy || !desk.work;
  if (busy) {
    clearTimeout(desk.renderTimer);
    stopPlayback();
    for (const id of ["approve", "play", "play-from-here", "download"]) $(id).disabled = true;
  } else renderNotation();
}

function renderLibrary() {
  const search = $("search").value.trim().toLocaleLowerCase();
  $("works").replaceChildren();
  for (const work of desk.data.works) {
    if (!`${work.title} ${work.composer}`.toLocaleLowerCase().includes(search)) continue;
    const button = document.createElement("button");
    button.className = "work-link" + (work.slug === desk.work?.slug ? " active" : "") +
      (work.review_state === "reviewed" ? " reviewed" : "");
    button.setAttribute("aria-current", work.slug === desk.work?.slug ? "page" : "false");
    const dot = document.createElement("span"); dot.className = "work-dot";
    const label = document.createElement("span"); label.textContent = work.title;
    button.append(dot, label);
    button.onclick = () => loadWork(work.slug);
    $("works").append(button);
  }
  const drafts = desk.data.works.filter(work => work.has_draft && work.review_state !== "reviewed").length;
  const approved = desk.data.works.filter(work => work.review_state === "reviewed").length;
  $("library-count").textContent = `${drafts} saved drafts · ${approved} reviewed · ${desk.data.works.length} available here`;
}

function setDirty() {
  if (!desk.work) return;
  desk.playbackValid = false;
  clearPlaybackSelection();
  stopPlayback();
  $("play").disabled = true;
  desk.dirty = true;
  $("dirty").textContent = "Unsaved changes";
  $("review-state").textContent = "Draft";
  $("review-state").classList.remove("reviewed");
  $("download").disabled = true;
  clearTimeout(desk.renderTimer);
  desk.renderTimer = setTimeout(renderNotation, 350);
}

function sources() {
  const images = desk.work.sources.filter(source => source.kind !== "pdf");
  $("source-select").replaceChildren();
  for (const source of images) {
    const option = document.createElement("option"); option.value = source.id;
    option.textContent = source.label; $("source-select").append(option);
  }
  const first = images.find(source => source.kind === "system") || images[0];
  if (first) $("source-select").value = first.id;
  $("source-select").disabled = !images.length;
  const pdf = desk.work.sources.find(source => source.kind === "pdf");
  $("source-pdf").hidden = !pdf;
  if (pdf) $("source-pdf").href = pdf.url;
  changeSource();
}

function changeSource() {
  const source = desk.work.sources.find(item => item.id === $("source-select").value);
  $("source-image").hidden = !source;
  $("source-empty").hidden = Boolean(source);
  if (source) {
    $("source-image").src = source.url;
    $("source-image").alt = `${desk.work.metadata.title} · ${source.label}`;
  } else $("source-empty").textContent = "No source image is available for this work yet.";
  $("zoom").value = 100; $("source-image").style.width = "100%";
}

async function loadWork(slug) {
  if (desk.loading) return;
  if (desk.dirty && !confirm("Leave this melody and discard the unsaved changes?")) return;
  setBusy(true);
  try {
    message("Opening melody…");
    const work = await api(`/api/work/${encodeURIComponent(slug)}`);
    clearPlaybackSelection();
    desk.work = work; desk.dirty = false; desk.reviewMs = 0; desk.lastTick = Date.now();
    desk.scoreBpm = 120; desk.tempoOverride = null;
    try {
      const stored = Number(localStorage.getItem(tempoKey()));
      if (Number.isFinite(stored) && stored >= 20 && stored <= 400) desk.tempoOverride = stored;
    } catch (_) {} // Playback still works when browser storage is unavailable.
    $("abc").value = work.abc;
    $("unresolved").value = work.unresolved.join("\n");
    $("review-notes").value = work.review_notes || "";
    $("title").textContent = work.metadata.title;
    $("metadata").textContent = [work.metadata.composer, work.metadata.rhythm].filter(Boolean).join(" · ");
    document.title = `${work.metadata.title} · score2abc`;
    $("dirty").textContent = "Saved";
    $("review-state").textContent = work.review_state === "reviewed" ? "Reviewed" : "Draft";
    $("review-state").classList.toggle("reviewed", work.review_state === "reviewed");
    const notices = [];
    const modelReviewNotice = work.review_state === "reviewed" ? "with your saved review." : "human source review is required.";
    if (work.edition_base) {
      const b = work.edition_base;
      const status = b.approved ? "approved revision " + b.revision : "draft";
      notices.push("Proposal based on " + b.edition_id + " · " + b.release + " · " + status +
        ". Saves stay in this workspace and leave the released edition unchanged.");
    } else if (work.draft_source === "model_from_manuscript") {
      const model = work.model_name || "Model";
      notices.push(`Draft: ${model}-assisted transcription from the manuscript; ${modelReviewNotice}`);
    } else if (work.source_status === "no_recognition") notices.push("This melody has no recognized transcription yet. Confirm the meter (M:) and key (K:) from the manuscript, then begin a draft.");
    else if (/fixture|manual|supplied/.test(work.source_status)) notices.push("Melody: supplied MusicXML, with your saved corrections when present.");
    else notices.push("Melody: automatic recognition; check it against the manuscript.");
    const chordNotices = {
      edition: "Chord symbols come from the selected edition.",
      supplied_musicxml: "Chord symbols: supplied MusicXML, with your saved corrections when present.",
      recognized_musicxml: "Chord symbols: automatic MusicXML recognition; check them against the manuscript.",
      automatic_ocr: "Chord symbols: automatic OCR proposals, with any saved corrections. They need review against the manuscript.",
      model_from_manuscript: `Chord symbols: model-assisted draft from the manuscript; ${modelReviewNotice}`,
      none: "No source chord symbols are available; any symbols entered in the editor are part of your draft.",
      unknown: "The source of this draft's chord symbols is not recorded; check them against the manuscript."
    };
    notices.push(chordNotices[work.chord_source] || chordNotices.unknown);
    if (work.base_changed) notices.push("Generated output has changed since this review began. Your saved corrections are preserved.");
    if (!canRender()) notices.push("The local ABC renderer is unavailable. Drafts can still be saved; preview, approval, and validated export need abc2svg and Node.js.");
    $("notice").textContent = notices.join(" "); $("notice").hidden = !notices.length;
    sources(); renderLibrary(); renderNotation(); updateTime();
    const url = new URL(location.href); url.searchParams.set("slug", slug);
    history.replaceState(null, "", url);
    message("Ready. Compare the manuscript and transcription, then save your corrections.");
  } catch (error) { message(error.message, true); }
  finally { setBusy(false); }
}

function renderNotation() {
  if (!desk.work || desk.loading) return;
  desk.playbackValid = false;
  stopPlayback(); desk.audioEvents = []; desk.chordEvents = []; desk.visualEvents = []; desk.symbols = [];
  $("notation").replaceChildren(); $("validation").replaceChildren();
  $("approve").disabled = true; $("download").disabled = true;
  $("play").disabled = true; $("play-from-here").disabled = true;
  if (!canRender()) {
    $("notation").textContent = "Preview requires the local ABC renderer."; return;
  }
  const errors = [], warnings = []; let markup = "", notes = 0, abc, playbackWarning = null;
  const text = $("abc").value;
  if (/^(?:M|K):\s*\?\s*$/m.test(text)) {
    errors.push("Confirm the meter (M:) and key (K:) from the manuscript.");
  }
  if (/^\s*(?:%%|I:)\s*(?:begin\w*|end\w*|include|abc-include|abcm2ps|ss-pref|js|javascript|ps|postscript|svg|html)\b/im.test(text) || /<\s*\/?\s*(?:script|svg|html|iframe)\b/i.test(text)) {
    $("validation").textContent = "Embedded code, markup, and external includes are not supported.";
    $("validation").className = "validation error"; return;
  }
  try {
    abc = new abc2svg.Abc({
      img_out: value => { markup += value; },
      errbld: (severity, value) => (String(severity).toLowerCase().startsWith("w") ? warnings : errors).push(value),
      read_file: () => { throw new Error("External includes are not supported."); },
      anno_stop: (type, start, end, x, y, width, height) => {
        if (!["note", "rest", "bar"].includes(type)) return;
        if (!Number.isInteger(start) || !Number.isInteger(end)) return;
        desk.symbols.push({start, end});
        abc.out_svg(`<rect class="score-hit" data-type="${type}" data-start="${start}" data-end="${end}" x="`);
        abc.out_sxsy(x, '" y="', y);
        abc.out_svg(`" width="${width.toFixed(2)}" height="${abc.sh(height).toFixed(2)}"/>`);
      },
      get_abcmodel: (first, voices) => {
        desk.scoreBpm = ReviewPlayback.initialBpm(first, abc2svg.C);
        playbackWarning ||= ReviewPlayback.playbackWarning(first, abc2svg.C);
        for (let symbol = first; symbol; symbol = symbol.ts_next) {
          if (symbol.type === abc2svg.C.NOTE) notes += symbol.notes.length;
        }
        if (!playbackWarning && typeof ToAudio !== "undefined") {
          desk.audioEvents.push(...ReviewPlayback.audioEvents(ToAudio, first, voices, abc2svg.C));
        }
      }
    });
    // Number written bars continuously across endings without changing the source text.
    // Keep fonts local: the separate playback parsers replace abc2svg's shared stylesheet.
    ReviewPlayback.withOverlayKeys(abc);
    abc.tosvg("layout", `%%fullsvg review\n%%partsbox true\n%%measurenb 0\n%%contbarnb true\n%%pagewidth ${Math.max(320, $("notation").clientWidth - 34)}px\n%%leftmargin 8px\n%%rightmargin 8px\n`);
    abc.tosvg("review", text);
    if (!errors.length && !playbackWarning && typeof ToAudio !== "undefined") {
      desk.visualEvents = ReviewPlayback.writtenEvents(abc2svg.Abc, ToAudio, abc2svg.C, text);
      const accompaniment = ReviewPlayback.accompaniment(abc2svg.Abc, ToAudio, abc2svg.C, text);
      desk.chordEvents = accompaniment.events;
      warnings.push(...accompaniment.warnings);
    }
    const safe = new DOMParser().parseFromString(`<div>${markup}</div>`, "text/html");
    // SVG output is locally generated; strip executable content as a second boundary.
    safe.querySelectorAll("script,iframe,object,embed,foreignObject").forEach(node => node.remove());
    safe.querySelectorAll("*").forEach(node => {
      for (const attr of [...node.attributes]) {
        if (/^on/i.test(attr.name) || (/href$/i.test(attr.name) && !attr.value.startsWith("#"))) node.removeAttribute(attr.name);
      }
    });
    $("notation").append(...safe.body.firstElementChild.childNodes);
    if (!notes) {
      const empty = document.createElement("p"); empty.className = "empty";
      empty.textContent = "Add notes to begin the transcription."; $("notation").append(empty);
    }
  } catch (error) { errors.push(error.message); }
  if (playbackWarning) warnings.push(playbackWarning);
  $("validation").className = "validation" + (errors.length ? " error" : "");
  const summary = document.createElement("p");
  summary.textContent = errors.length ? "Check the notation before marking this score reviewed." : notes ? `${notes} notes rendered. Check the music against the source.` : "No notes yet. You can save this incomplete draft.";
  $("validation").append(summary);
  for (const item of [...errors, ...warnings]) {
    const line = document.createElement("p"); line.textContent = item; $("validation").append(line);
  }
  const hasUnresolved = $("unresolved").value.trim().length > 0;
  if (hasUnresolved) {
    const blocker = document.createElement("p"); blocker.className = "approval-blocker";
    blocker.textContent = "Open questions block Mark reviewed. Move resolved answers to Review notes.";
    $("validation").append(blocker);
  }
  $("approve").disabled = errors.length > 0 || !notes || hasUnresolved;
  desk.playbackValid = errors.length === 0 && !playbackWarning && desk.audioEvents.some(event => event[2] >= 0 && event[3] > 0 && event[5] > 0);
  showTempo();
  const selected = [...$("notation").querySelectorAll(".score-hit")].filter(hit =>
    ["note", "rest"].includes(hit.dataset.type) && Number(hit.dataset.start) === desk.selectedSourceIndex);
  if (!selected.length) desk.selectedSourceIndex = null;
  selected.forEach(hit => hit.classList.add("selected"));
  updatePlaybackControls();
  $("download").disabled = desk.dirty || desk.work.revision < 1 || !desk.work.validation?.valid;
}

async function save(reviewState = "draft") {
  if (!desk.work || desk.loading) return;
  setBusy(true);
  try {
    message("Saving corrections…");
    const work = await api(workPath(), {method: "POST", headers: {
      "Content-Type": "application/json", "X-Review-Token": desk.data.csrf_token
    }, body: JSON.stringify({revision: desk.work.revision, abc: $("abc").value,
      unresolved: $("unresolved").value.split("\n").map(line => line.trim()).filter(Boolean),
      review_notes: $("review-notes").value,
      review_state: reviewState, review_ms: Math.round(desk.reviewMs),
      reported_actor: "human"})});
    desk.work = work; desk.dirty = false; desk.reviewMs = 0;
    const listed = desk.data.works.find(item => item.slug === work.slug);
    listed.review_state = work.review_state; listed.has_draft = true;
    $("dirty").textContent = "Saved";
    $("review-state").textContent = reviewState === "reviewed" ? "Reviewed" : "Draft";
    $("review-state").classList.toggle("reviewed", reviewState === "reviewed");
    renderLibrary(); renderNotation(); updateTime();
    message(reviewState === "reviewed" ? "Review recorded. Your transcription is ready to download." : "Draft saved. Your corrections will survive reopening and pipeline reruns.");
    if (work.validation?.errors?.length) message("Draft saved with notation errors. Resolve them before approval or export.");
  } catch (error) { message(error.message, true); }
  finally { setBusy(false); }
}

function tempoKey() { return `score2abc.review.bpm.v1:${desk.work.slug}`; }

function showTempo() {
  $("bpm").min = Math.min(20, desk.scoreBpm);
  $("bpm").max = Math.max(400, desk.scoreBpm);
  $("bpm").value = desk.tempoOverride ?? desk.scoreBpm;
  $("bpm").removeAttribute("aria-invalid");
  $("reset-tempo").title = `Restore ${desk.scoreBpm} quarter-note BPM from the score (120 if unspecified).`;
}

function changeTempo(reset = false) {
  if (!desk.work || desk.loading) return;
  stopPlayback();
  const bpm = reset ? desk.scoreBpm : Number($("bpm").value);
  if (!Number.isFinite(bpm) || bpm < Number($("bpm").min) || bpm > Number($("bpm").max)) {
    $("bpm").setAttribute("aria-invalid", "true"); updatePlaybackControls();
    message(`Choose a BPM from ${$("bpm").min} to ${$("bpm").max}.`, true); return;
  }
  desk.tempoOverride = reset ? null : bpm;
  try {
    if (reset) localStorage.removeItem(tempoKey());
    else localStorage.setItem(tempoKey(), String(bpm));
  } catch (_) {}
  showTempo();
  updatePlaybackControls();
  message(`Playback tempo: ${bpm} BPM. Press Play or Play from here to restart.`);
}

async function play(fromHere = false) {
  if (!desk.playbackValid || desk.loading || $("bpm").getAttribute("aria-invalid") === "true") return;
  const streams = fromHere ? ReviewPlayback.fromSelection(desk.audioEvents, desk.chordEvents,
    desk.visualEvents, desk.selectedSourceIndex) : {
    audioEvents: desk.audioEvents, chordEvents: desk.chordEvents, visualEvents: desk.visualEvents};
  if (!streams) {
    message("Click a note or rest visited by the playback route, then press Play from here."); return;
  }
  stopPlayback();
  const revision = desk.playbackRevision;
  const Context = window.AudioContext || window.webkitAudioContext;
  if (!Context) { message("Audio playback is unavailable in this browser.", true); return; }
  try {
    desk.audio ||= new Context(); await desk.audio.resume();
    if (revision !== desk.playbackRevision) return;
    const rate = (desk.tempoOverride ?? desk.scoreBpm) / desk.scoreBpm;
    desk.playbackRate = rate;
    const base = desk.audio.currentTime + .1;
    let last = 0;
    for (const event of streams.audioEvents) {
      const [, time, instrument, pitch, duration, volume] = event;
      if (instrument < 0 || pitch <= 0 || volume <= 0 || duration <= 0) continue;
      if (![time, pitch, duration].every(Number.isFinite) || time > 1800) continue;
      scheduleTone(pitch, base + time / rate, Math.min(duration, 60) / rate, .075, "triangle");
      last = Math.max(last, time + Math.min(duration, 60));
    }
    for (const chord of streams.chordEvents) {
      if (![chord.start, chord.duration].every(Number.isFinite) || chord.start < 0 ||
          chord.start > 1800 || chord.duration <= 0) continue;
      const pitches = [...new Set(chord.pitches)].filter(pitch => Number.isFinite(pitch) && pitch > 0 && pitch < 128);
      if (!pitches.length) continue;
      const duration = Math.min(chord.duration, 1800 - chord.start);
      for (const pitch of pitches) {
        scheduleTone(pitch, base + chord.start / rate, duration / rate, .045 / pitches.length, "sine");
      }
      last = Math.max(last, chord.start + duration);
    }
    for (const event of streams.visualEvents) last = Math.max(last, event.end);
    desk.runningVisualEvents = streams.visualEvents;
    desk.playbackStart = base; desk.playbackEnd = base + last / rate; desk.playing = true;
    desk.playbackFrame = requestAnimationFrame(followPlayback);
    $("stop").disabled = false; updatePlaybackControls();
    message(`Playing ${fromHere ? "from the selection " : ""}at ${desk.tempoOverride ?? desk.scoreBpm} BPM${streams.chordEvents.length ? " with quiet chord accompaniment" : ""}.`);
  } catch (error) { stopPlayback(); message(error.message, true); }
}

function scheduleTone(pitch, start, duration, level, waveform) {
  if (duration <= 0) return;
  const oscillator = desk.audio.createOscillator(), gain = desk.audio.createGain();
  const finish = start + duration;
  const attack = Math.min(waveform === "sine" ? .025 : .008, duration / 4);
  const release = Math.min(waveform === "sine" ? .08 : .04, duration / 3);
  oscillator.type = waveform;
  oscillator.frequency.value = 440 * 2 ** ((pitch - 69) / 12);
  gain.gain.setValueAtTime(0, start);
  gain.gain.linearRampToValueAtTime(level, start + attack);
  gain.gain.setValueAtTime(level, finish - release);
  gain.gain.linearRampToValueAtTime(0, finish);
  oscillator.connect(gain); gain.connect(desk.audio.destination);
  oscillator.start(start); oscillator.stop(finish + .01);
  oscillator.onended = () => { oscillator.disconnect(); gain.disconnect(); };
  desk.oscillators.push(oscillator);
}

function followPlayback() {
  if (!desk.playing) return;
  if (desk.audio.currentTime >= desk.playbackEnd + .025) {
    stopPlayback(); return;
  }
  const active = ReviewPlayback.activeAt(desk.runningVisualEvents, (desk.audio.currentTime - desk.playbackStart) * desk.playbackRate);
  const indices = new Set(active.map(event => event.index));
  if (indices.size !== desk.highlighted.size || [...indices].some(index => !desk.highlighted.has(index))) {
    for (const hit of $("notation").querySelectorAll(".score-hit")) {
      hit.classList.toggle("playing", indices.has(Number(hit.dataset.start)));
    }
    desk.highlighted = indices;
  }
  const newest = active[active.length - 1]?.index;
  if ($("follow-playback").checked && newest !== undefined && newest !== desk.followIndex) {
    const hit = $("notation").querySelector(`.score-hit[data-start="${newest}"]`);
    if (hit) {
      const viewport = $("notation"), bounds = viewport.getBoundingClientRect();
      const rect = hit.getBoundingClientRect();
      if (rect.top < Math.max(0, bounds.top) + 20 ||
          rect.bottom > Math.min(window.innerHeight, bounds.bottom) - 20) {
        hit.scrollIntoView({block: "nearest", inline: "nearest", behavior: "smooth"});
      }
    }
    desk.followIndex = newest;
  }
  desk.playbackFrame = requestAnimationFrame(followPlayback);
}

function stopPlayback() {
  desk.playbackRevision++; desk.playing = false; desk.runningVisualEvents = [];
  cancelAnimationFrame(desk.playbackFrame);
  desk.highlighted.clear(); desk.followIndex = null;
  $("notation").querySelectorAll(".playing").forEach(node => node.classList.remove("playing"));
  for (const oscillator of desk.oscillators) { try { oscillator.stop(); } catch (_) {} }
  desk.oscillators = []; $("stop").disabled = true;
  updatePlaybackControls();
}

function updateTime() {
  const minutes = ((desk.work?.active_review_ms || 0) + desk.reviewMs) / 60000;
  $("review-time").textContent = `Active review: ${minutes.toFixed(1)} min`;
}

document.addEventListener("pointerdown", () => { desk.lastAction = Date.now(); });
document.addEventListener("keydown", event => {
  desk.lastAction = Date.now();
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") {
    event.preventDefault(); save("draft");
  }
});
setInterval(() => {
  const now = Date.now();
  if (desk.work && !desk.loading && !document.hidden && document.hasFocus() && now - desk.lastAction < 30000) {
    desk.reviewMs += now - desk.lastTick;
  }
  desk.lastTick = now; updateTime();
}, 1000);
window.addEventListener("beforeunload", event => {
  if (desk.dirty) { event.preventDefault(); event.returnValue = ""; }
});
$("search").addEventListener("input", renderLibrary);
$("abc").addEventListener("input", setDirty);
$("unresolved").addEventListener("input", setDirty);
$("review-notes").addEventListener("input", setDirty);
$("source-select").addEventListener("change", changeSource);
$("zoom").addEventListener("input", () => { $("source-image").style.width = `${$("zoom").value}%`; });
$("save").onclick = () => save("draft");
$("approve").onclick = () => save("reviewed");
$("play").onclick = () => play(); $("play-from-here").onclick = () => play(true);
$("stop").onclick = stopPlayback;
$("bpm").addEventListener("input", () => changeTempo());
$("reset-tempo").onclick = () => changeTempo(true);
$("download").onclick = () => { if (!desk.dirty) location.href = `${workPath()}/export.abc`; };
$("notation").onclick = event => {
  if (desk.loading) return;
  const hit = event.target.closest(".score-hit"); if (!hit) return;
  stopPlayback(); clearPlaybackSelection();
  if (["note", "rest"].includes(hit.dataset.type)) desk.selectedSourceIndex = Number(hit.dataset.start);
  hit.classList.add("selected");
  const editor = $("abc"), pageX = window.scrollX, pageY = window.scrollY;
  editor.setSelectionRange(Number(hit.dataset.start), Number(hit.dataset.end));
  editor.focus({preventScroll: true});
  revealEditorSelection(editor, Number(hit.dataset.start));
  window.scrollTo(pageX, pageY);
  updatePlaybackControls();
  message(desk.selectedSourceIndex === null ? "Bar selected in the editor. Click a note or rest to choose a playback start." :
    "Playback start selected. Press Play from here to start at its first performed visit.");
};
window.addEventListener("resize", () => {
  clearTimeout(desk.renderTimer); desk.renderTimer = setTimeout(renderNotation, 300);
});
api("/api/state").then(data => {
  desk.data = data; renderLibrary();
  const requested = new URL(location.href).searchParams.get("slug");
  const slug = data.works.find(work => work.slug === requested)?.slug || data.initial_slug || data.works[0]?.slug;
  if (slug) return loadWork(slug);
  $("title").textContent = "No melodies available";
  message("Ingest a collection to begin reviewing.");
}).catch(error => message(error.message, true));
