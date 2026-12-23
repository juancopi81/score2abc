// Independent check using Tinta y Aire's ABCJS reader and browser arrangement.
// Run from score2abc. Import the pure builder functions without running build().
import { strict as assert } from "node:assert";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [, , library, website] = process.argv;
if (!library || !website) throw new Error("Expected LIBRARY and TINTA_Y_AIRE paths");
const load = path => import(pathToFileURL(resolve(website, path)));
const { make } = await load("tools/build.mjs");
const { readScore, buildTimeline } = await load("src/timeline.js");
const { arrange } = await load("src/arrange.js");
const text = path => readFileSync(resolve(library, path), "utf8");
const json = path => JSON.parse(text(path));
const sha = path => createHash("sha256").update(text(path)).digest("hex");
const catalog = json("catalog.json");
// Only the private dataset export omits the local review files.
const inputsToCheck = catalog.scope === "private_dataset"
  ? ["abc", "canonical", "events", "download"]
  : ["abc", "canonical", "events", "notes", "download"];
const group = (events, visits, clock, field) => {
  const groups = visits.map(() => []);
  let visit = 0;
  for (const event of [...events].sort((a,b) => a.time - b.time)) {
    while (visit + 1 < visits.length && visits[visit+1][clock] <= event.time + 1e-6) visit++;
    groups[visit].push(event[field]);
  }
  return groups.map(list => list.sort((a,b) => a-b));
};
const results = [];
for (const r of catalog.works) {
  const canon = json(r.canonical);
  const perf = json(r.events);
  const inputs = Object.fromEntries(inputsToCheck.map(field => [field, sha(r[field])]));
  const open = name => {
    const contents = text(name);
    assert.equal(createHash("sha256").update(contents).digest("hex"), r.hashes[name], name);
    return contents;
  };
  const options = { release: catalog.release_version };
  const tune = make(r, open, options);
  const download = make({...r, abc: r.download, abc_sha256: inputs.download}, open, options);
  assert.equal(tune.download, text(r.download), r.title + " download bytes");
  assert.equal(tune.abc, download.abc, r.title + " standalone ABC");
  const score = readScore(globalThis.ABCJS, tune.abc);
  const heads = canon.measures.map(() => []);
  const elapsed = canon.measures.map(() => 0);
  for (const n of [...score.notes, ...score.others]) {
    // ABCJS restarts its line-local clock mid-bar at manuscript line breaks.
    // The player accumulates primary-voice beats across these breaks.
    const at = n.voice ? n.at : elapsed[n.bar];
    if (!n.voice) elapsed[n.bar] += n.beats;
    for (const pitch of n.pitches) {
      heads[n.bar].push([n.voice, Math.round(384*at), Math.round(384*n.beats), pitch]);
    }
  }
  for (const [i, bar] of canon.measures.entries()) {
    assert.equal(Math.round(384*elapsed[i]), bar.duration_ticks, r.title + " bar " + (i+1));
    const expected = bar.notes.map(n => {
      assert.match(n.voice, /^1o*$/, "The ABCJS check supports one staff with overlays");
      return [n.voice.length - 1, n.onset_ticks, n.duration_ticks, n.pitch_midi];
    });
    assert.deepEqual(heads[i].sort(), expected.sort(), r.title + " written bar " + (i+1));
  }
  const t = buildTimeline(score, tune.info);
  const sounded = arrange(t, tune.info).filter(n => n.part === "melody");
  assert.deepEqual(t.visits.map(v=>v.bar+1), canon.route, r.title + " route");
  const left = group(sounded, t.visits, "start", "midi");
  const right = group(perf.melody, perf.visits, "time", "midi");
  for (let i=0; i<left.length; i++) {
    assert.deepEqual(left[i], right[i], r.title + " performed visit " + (i+1));
  }
  results.push({edition_id:r.edition_id, id:r.id, written:heads.flat().length,
    visits:t.visits.length, attacks:sounded.length, inputs});
}
console.log(JSON.stringify({reader:"Tinta y Aire / ABCJS", results},null,2));
