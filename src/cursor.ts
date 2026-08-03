/**
 * Paging that survives the index changing underneath it.
 *
 * `search(query, offset, limit)` is the obvious interface and it is wrong
 * the moment anything is written. Delete one document ranked above the
 * window and every later document shifts up by one, so page two starts
 * where page one ended MINUS one — and that document is never returned.
 * Insert one and page two repeats a document page one already showed.
 *
 * Neither shows up as an error. The caller gets nine results where ten
 * were available, or the same document twice, and both look like the
 * index's opinion rather than a paging bug.
 *
 * So the position is a KEY, not a count: the score and id of the last
 * candidate examined. "Everything ranked after this one" means the same
 * thing whatever happens to the documents ranked before it.
 */

import { RetrievalError, type Scored } from './types.js';

export interface Cursor {
  score: number;
  id: string;
  /**
   * The ranking this position was taken from.
   *
   * A score and an id locate a document within ONE ranking. Hand the same
   * cursor to a later call after the document has been rescored below it
   * and the document now qualifies as "after the cursor" — so it comes
   * back a second time, and the second call has no way to know, because it
   * built a fresh seen-set and compares versions only within itself.
   *
   * Carrying the version makes that detectable: a resumed scan whose
   * source reports a different ranking stops claiming completeness.
   */
  version?: string | number;
}

export function cursorOf(document: Scored, version?: string | number): Cursor {
  return version === undefined
    ? { score: document.score, id: document.id }
    : { score: document.score, id: document.id, version };
}

/**
 * Ranking order: score descending, then id ascending.
 *
 * The id tiebreak is not cosmetic. Scores collide constantly — quantised
 * vectors, keyword matches, anything with a bounded range — and a cursor
 * that carries only a score cannot say WHICH of the tied documents it
 * stopped at. Every one of them is both before and after the cursor.
 */
export function compare(a: Scored, b: Scored): number {
  if (a.score !== b.score) return b.score - a.score;
  return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
}

/** True when `document` ranks strictly after `cursor`. */
export function isAfter(document: Scored, cursor: Cursor): boolean {
  return compare(document, cursor) > 0;
}

/**
 * Check a page against the ordering the cursor depends on.
 *
 * A source that returns its results in a different order than its cursor
 * implies makes exactly-once impossible: "after this key" no longer
 * describes a suffix of the results. That is a bug in the source, and
 * reporting it beats returning a silently wrong page.
 */
export function assertOrdered(items: readonly Scored[], after: Cursor | null): void {
  for (let i = 0; i < items.length; i++) {
    const item = items[i]!;
    if (typeof item?.id !== 'string' || item.id.length === 0) {
      throw new RetrievalError(`Candidate ${i} has no id`, 'sourceContract');
    }
    if (typeof item.score !== 'number' || !Number.isFinite(item.score)) {
      throw new RetrievalError(
        `Candidate ${JSON.stringify(item.id)} has a non-finite score (${item.score}); it cannot ` +
          'be ordered, so no cursor can describe a position relative to it',
        'sourceContract',
      );
    }
    const previous = i > 0 ? items[i - 1]! : null;
    if (previous && compare(previous, item) > 0) {
      throw new RetrievalError(
        `The source returned ${JSON.stringify(item.id)} (score ${item.score}) after ` +
          `${JSON.stringify(previous.id)} (score ${previous.score}), which is out of ranking ` +
          'order — a cursor cannot describe a suffix of results that are not sorted',
        'sourceContract',
      );
    }
  }
}
