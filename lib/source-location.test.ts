import { test } from 'node:test';
import assert from 'node:assert/strict';
import { sourceLocation } from './source-location.ts';

test('PDF passages show their page or pages', () => {
  assert.equal(sourceLocation('Cases/x.pdf', 3, 3), 'p. 3');
  assert.equal(sourceLocation('Cases/x.pdf', 3, 4), 'pp. 3-4');
  assert.equal(sourceLocation('Cases/x.pdf', 3, undefined), 'p. 3');
});

test('deck passages show slides', () => {
  assert.equal(sourceLocation('Deck.PPTX', 5, 5), 'slide 5');
  assert.equal(sourceLocation('Deck.pptx', 5, 7), 'slides 5-7');
});

test('passages without page numbers show nothing', () => {
  assert.equal(sourceLocation('notes.docx', undefined, undefined), null);
  assert.equal(sourceLocation('old.pdf', null, null), null);
  assert.equal(sourceLocation('odd.pdf', 0, 2), null);
});

test('an end before the start is ignored', () => {
  assert.equal(sourceLocation('x.pdf', 4, 2), 'p. 4');
});
