// Load the real Tinta y Aire builder and sharing code. The only output
// directory is a fresh, private temporary folder owned by this process.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [, , library, website] = process.argv;
if (!website) throw new Error("Expected LIBRARY and TINTA_Y_AIRE paths");
const load = name => import(pathToFileURL(resolve(website, name)));
const { build } = await load("tools/build.mjs");
const { abcFile } = await load("src/share.js");
const read = name => readFileSync(name, "utf8");
const json = name => JSON.parse(read(name));
const index = json(join(website, "tunes/index.json"));
const stories = json(join(website, "stories.json"));
const catalogText = read(join(library, "catalog.json"));
const catalog = JSON.parse(catalogText);

const room = mkdtempSync(join(tmpdir(), "score2abc-site-"));
try {
  const out = join(room, "made");
  const data = build({ root: resolve(website), datasets: [{path: resolve(library)}],
    out, ours: index.samples, stories });
  assert.deepEqual(data.waiting, []);
  assert.deepEqual(data.silent, []);
  const [version] = data.libraries;
  assert.equal(version.release, catalog.release_version);
  assert.equal(version.catalog, createHash("sha256").update(catalogText).digest("hex"));
  const pages = new Map(data.tunes.map(t => [t.id, t]));
  assert.equal(pages.size, catalog.works.length);
  assert.equal(data.tunes.length, pages.size);
  for (const p of catalog.people) {
    const entry = data.people[p.person_id];
    assert.equal(entry.name, p.name);
    assert.deepEqual(entry.aliases, p.aliases);
    assert.deepEqual(entry.previous ?? [], p.previous_ids ?? []);
  }
  const downloads = [];
  let captions = 0;
  for (const r of catalog.works) {
    const page = pages.get(r.edition_id);
    assert.equal(page.work, r.work_id);
    assert.equal(page.collection, r.collection_id);
    assert.deepEqual(page.composers, r.credits.filter(c => c.role === "composer" && c.person_id)
      .map(c => c.person_id));
    const info = json(join(out, page.id, "tune.json"));
    assert.equal(info.made.abc, r.abc_sha256);
    assert.equal(info.made.release, catalog.release_version);
    assert.equal(info.status, r.approved ? "approved" : "draft");
    const story = stories[r.work_id];
    if (story?.about) assert.deepEqual(info.about, story.about);
    if (r.book_url) assert.ok(info.elsewhere.some(x => x.url === r.book_url));
    for (const link of r.links) {
      const item = info.elsewhere.find(x => x.url === link.url);
      assert.ok(item, link.url);
      if (link.reader_label) {
        assert.deepEqual(item.link, link.reader_label);
        captions += 2;
      }
    }
    const raw = read(join(out, page.id, "download.abc"));
    assert.equal(raw, read(join(library, r.download ?? r.abc)));
    for (const language of ["es", "en"]) {
      const { text } = abcFile(raw, info, language, index.sharing);
      assert.ok(text.includes("N:" + r.edition_id + ", " + catalog.release_version));
      downloads.push({ id: page.id, language, text });
    }
  }
  process.stdout.write(JSON.stringify({ catalog: version.catalog, pages: pages.size,
    people: catalog.people.length, captions, downloads }));
} finally {
  rmSync(room, {recursive: true, force: true});
}
