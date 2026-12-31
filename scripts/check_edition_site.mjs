// Load the real Tinta y Aire builder and sharing code. The only output
// directory is a fresh, private temporary folder owned by this process.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { checkComposers, editorialCredit, printedSource } from "./site_credits.mjs";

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
const cleared = catalog.scope === "cleared_selection";
const openMode = index.sharing === "private" ? "open" : index.sharing;
const downloadTerms = catalog.songbook_version ? (cleared ? openMode : "private") : index.sharing;

function checkPages(out, id, record, manuscript) {
  assert.equal(manuscript.pages.length, record.images.length);
  for (const [i, page] of manuscript.pages.entries()) {
    const copy = readFileSync(join(out, id, page.file));
    assert.ok(copy.equals(readFileSync(join(library, record.images[i]))));
  }
  return manuscript.pages.length;
}

const room = mkdtempSync(join(tmpdir(), "score2abc-site-"));
try {
  const out = join(room, "made");
  const data = build({ root: resolve(website), datasets: [{path: resolve(library)}],
    out, ours: index.samples, stories, sharing: cleared ? openMode : "private",
    terms: cleared ? index.collections : {} });
  assert.deepEqual(data.waiting, []);
  assert.deepEqual(data.silent, []);
  const [version] = data.libraries;
  assert.equal(version.release, catalog.release_version);
  assert.equal(version.catalog, createHash("sha256").update(catalogText).digest("hex"));
  const pages = new Map(data.tunes.map(t => [t.id, t]));
  assert.equal(pages.size, catalog.works.length);
  assert.equal(data.tunes.length, pages.size);
  if (cleared && catalog.pending_works) {
    const listings = new Map(catalog.pending_works.map(r => [r.edition_id, r]));
    assert.equal(listings.size, catalog.pending_works.length);
    assert.equal(data.pending.length, listings.size);
    for (const entry of data.pending) {
      const row = listings.get(entry.id);
      assert.ok(row && !pages.has(entry.id), entry.id);
      assert.equal(entry.title, row.title);
      checkComposers(row, entry);
      listings.delete(entry.id);
    }
    assert.equal(listings.size, 0);
  }
  for (const p of catalog.people) {
    const entry = data.people[p.person_id];
    assert.equal(entry.name, p.name);
    assert.deepEqual(entry.aliases, p.aliases);
    assert.deepEqual(entry.previous ?? [], p.previous_ids ?? []);
  }
  const downloads = [];
  const printed = { works: 0, incorrectSources: [], missingEditorialCredits: [],
    mismatchedRegions: 0, regions: 0, mismatchedBars: 0, bars: 0, barDetails: [] };
  let captions = 0;
  let scans = 0;
  let mapped = 0;
  let insertions = 0;
  for (const r of catalog.works) {
    const page = pages.get(r.edition_id);
    assert.equal(page.title, r.title);
    assert.equal(page.work, r.work_id);
    assert.equal(page.collection, r.collection_id);
    checkComposers(r, page);
    const info = json(join(out, page.id, "tune.json"));
    assert.equal(info.title, r.title);
    assert.equal(info.made.abc, r.abc_sha256);
    assert.equal(info.made.release, catalog.release_version);
    assert.equal(info.status, r.approved ? "approved" : "draft");
    if (cleared) {
      assert.equal(r.publication.metadata, "cleared");
      assert.equal(r.publication.abc, "cleared");
      if (r.alignment) assert.equal(r.publication.alignment, "cleared");
      // Lead sheets document a reduction decision per bar. The site excludes
      // those from its count of disputed transcription readings.
      const reduced = r.arrangement === "editorial_lead_sheet";
      assert.equal(Boolean(page.reduced), reduced);
      assert.equal(page.size.decisions, reduced ? 0 : r.decision_count);
      if (r.images) {
        assert.equal(r.publication.images, "cleared");
        scans += checkPages(out, page.id, r, info.manuscript);
      }
    }
    const pianoManuscript = r.source_kind === "manuscript" && r.source_instrumentation === "piano";
    if (r.source_kind === "printed_piano" || pianoManuscript) {
      printed.works++;
      const languages = ["es", "en"];
      if (languages.some(lang => pianoManuscript
          ? !r.source_repository || !info.source[lang].includes(r.source_repository)
            || !/piano/i.test(info.source[lang]) || !/manuscri|handwrit/i.test(info.source[lang])
          : !printedSource(r, info.source[lang])))
        printed.incorrectSources.push(page.id);
      if (languages.some(lang => !editorialCredit(info.source[lang], lang) ||
          info.changes[lang].some(x => /tal cual de la colección|straight from the collection/i.test(x))))
        printed.missingEditorialCredits.push(page.id);
      if (r.images && r.alignment) {
        const ms = info.manuscript;
        if (!cleared) checkPages(out, page.id, r, ms);
        const { systems, bars, display_page, display_pages } = json(join(library, r.alignment));
        const displays = display_pages ?? [display_page];
        assert.equal(ms.pages.length, displays.length);
        for (const [i, display] of displays.entries()) {
          assert.deepEqual([ms.pages[i].width, ms.pages[i].height], [display.width, display.height]);
          if (!cleared) assert.equal(r.source_sha256, display.source_sha256);
        }
        assert.equal(ms.bars.length, bars.length);
        for (const [i, s] of systems.entries()) {
          printed.regions++;
          const line = ms.lines[i];
          if (line?.page !== s.page - 1 ||
              JSON.stringify(line.area) !== JSON.stringify(s.area)) printed.mismatchedRegions++;
        }
        for (const b of bars) {
          printed.bars++;
          const i = systems.findIndex(s => s.page === b.page && s.system === b.system);
          assert.ok(i >= 0, page.id);
          if (ms.bars[b.bar - 1] !== i) {
            printed.mismatchedBars++;
            printed.barDetails.push({ id: page.id, title: r.title, bar: b.bar, written: b.written,
              expected: b.system, actual: systems[ms.bars[b.bar - 1]]?.system ?? null });
          }
        }
      }
    } else if (cleared && r.images && r.alignment) {
      const ms = info.manuscript;
      const { systems, bars } = json(join(library, r.alignment));
      assert.equal(ms.bars.length, r.written);
      assert.equal(bars.length, r.written);
      for (const b of bars) {
        if (b.kind === "editorial_insertion") {
          assert.equal(b.source_bar_id, null);
          insertions++;
          continue;
        }
        const line = ms.lines[ms.bars[b.written_bar - 1]];
        const system = systems.find(s => s.page === b.page && s.system === b.system);
        assert.ok(b.source_bar_id && line && system, page.id);
        assert.deepEqual([line.page + 1, line.from + 1, line.to + 1],
          [b.page, system.first_bar, system.last_bar]);
        mapped++;
      }
    }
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
      const { text } = abcFile(raw, info, language, downloadTerms);
      assert.ok(text.includes("N:" + r.edition_id + ", " + catalog.release_version));
      if (r.source_kind === "printed_piano" || pianoManuscript) {
        const source = info.source[language].replace(/\s+/g, " ").replaceAll("%", "\\%").trim();
        assert.ok(text.split("\n").includes("S:" + source), page.id);
      }
      downloads.push({ id: page.id, language, text });
    }
  }
  const missingTerms = catalog.collections.filter(c =>
    !index.collections[c.collection_id]?.rights).map(c => c.collection_id);
  process.stdout.write(JSON.stringify({ catalog: version.catalog, pages: pages.size,
    people: catalog.people.length, captions, downloads,
    ...(catalog.songbook_version && cleared && { missingTerms }),
    ...(printed.works && { printed }),
    ...(cleared && catalog.pending_works && { pending: data.pending.length }),
    ...(cleared && { scans, mapped, insertions, downloadTerms }) }));
} finally {
  rmSync(room, {recursive: true, force: true});
}
