// Compare the bilingual site and ABC credits with the catalog. An anonymous
// credit can have a stable catalog identifier without identifying a person.
import assert from "node:assert/strict";

export function checkComposers(row, entry) {
  if (row.composer_certainty === "unknown") {
    assert.deepEqual(entry.composers, [], row.edition_id);
    assert.equal(entry.composer.es, "Anónimo");
    assert.equal(entry.composer.en, "Anonymous");
    return;
  }
  assert.deepEqual(entry.composers, row.credits
    .filter(c => c.role === "composer" && c.person_id).map(c => c.person_id), row.edition_id);
}

export function printedSource(row, source) {
  return Boolean(row.source_title && source.includes(row.source_title) &&
    (!row.issue || source.includes(String(row.issue))) &&
    (!row.source_repository || source.includes(row.source_repository)) &&
    !/Jaime Llano|manuscri|handwrit/i.test(source));
}

export function editorialCredit(source, language) {
  const [reduction, chords, inferred] = language === "es"
    ? [/\breducci[oó]n\b|\breducimos\b/i, /\bacordes?\b|\bcifrado\b/i,
       /inferid|editorial|propuesta nuestra|propuesta de la edici[oó]n/i]
    : [/\breduction\b|\breduce\b|\blead sheet\b/i, /\bchords?\b/i,
       /inferred|editorial|our suggestion|we suggest/i];
  return reduction.test(source) && source.split(/[.!?]/).some(s => chords.test(s) && inferred.test(s)) &&
    !/tal cual de la colección|straight from the collection/i.test(source);
}
