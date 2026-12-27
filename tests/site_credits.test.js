const test = require("node:test");
const assert = require("node:assert/strict");
const helpers = import("../scripts/site_credits.mjs");

test("a catalog placeholder for an anonymous work never becomes a composer filter", async () => {
  const { checkComposers } = await helpers;
  const row = { edition_id: "x", composer_certainty: "unknown",
    credits: [{ role: "composer", person_id: "x-anonymous" }] };
  const entry = { composers: [], composer: { es: "Anónimo", en: "Anonymous" } };
  checkComposers(row, entry);
  assert.throws(() => checkComposers(row, { ...entry, composers: ["x-anonymous"] }));
  assert.throws(() => checkComposers(row, { ...entry, composer: { en: "Anonymous" } }));
  const signed = { ...row, composer_certainty: "as_credited",
    credits: [{ role: "composer", person_id: "person" }] };
  assert.throws(() => checkComposers(signed, entry));
  checkComposers(signed, { composers: ["person"] });
});

test("printed sources identify the paper, issue and repository together", async () => {
  const { printedSource } = await helpers;
  const row = { source_title: "Paper", issue: 34, source_repository: "Library" };
  assert.ok(printedSource(row, "Paper, issue 34. Copy from Library."));
  for (const source of ["Paper 34", "Paper, Library", "Other 34, Library",
    "Handwritten Paper 34, Library"]) assert.equal(printedSource(row, source), false);
});

test("in both languages the credit identifies reduction and inferred chords", async () => {
  const { editorialCredit } = await helpers;
  assert.ok(editorialCredit("Aquí la reducimos a una melodía. Los acordes son una propuesta nuestra.", "es"));
  assert.ok(editorialCredit("We reduce it to one line. The chords are our suggestion.", "en"));
  assert.ok(editorialCredit("Editorial lead sheet with inferred chords.", "en"));
  assert.ok(editorialCredit("Reducción con cifrado inferido.", "es"));
  assert.equal(editorialCredit("Editorial reduction. The chords are printed.", "en"), false);
  assert.equal(editorialCredit("Los acordes son una propuesta nuestra.", "es"), false);
  assert.equal(editorialCredit("Editorial reduction with chords straight from the collection.", "en"), false);
});
