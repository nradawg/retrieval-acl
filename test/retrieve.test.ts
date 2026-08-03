import { describe, expect, it, vi } from 'vitest';
import {
  RetrievalError,
  compare,
  isAfter,
  retrieve,
  type Authorizer,
  type CandidateSource,
  type Cursor,
  type Prefilter,
  type Scored,
} from '../src/index.js';

interface Doc extends Scored {
  owner: string;
}

const docs = (count: number, owner = (i: number) => (i % 2 === 0 ? 'a' : 'b')): Doc[] =>
  Array.from({ length: count }, (_, i) => ({ id: `d${String(i).padStart(3, '0')}`, score: 1 - i / 1000, owner: owner(i) }));

/**
 * A source backed by a mutable array, paging by key the way a real one must.
 *
 * It reports a ranking version, because a multi-page scan cannot claim to
 * be the true top-k without one.
 */
function arraySource(store: { docs: Doc[] }, version: string | null = 'v1'): CandidateSource<Doc> {
  return {
    async page(after: Cursor | null, limit: number) {
      const sorted = [...store.docs].sort(compare);
      const rest = after ? sorted.filter((doc) => isAfter(doc, after)) : sorted;
      const items = rest.slice(0, limit);
      // `null` means "this source never says". Passing `undefined` would
      // take the default instead, which is the opposite of the point.
      return { items, done: items.length === rest.length, version: version ?? undefined };
    },
  };
}

const allowOwner = (owner: string): Authorizer<Doc> => async (doc) =>
  doc.owner === owner ? 'allow' : 'deny';

// ---------------------------------------------------------------------------
// Filling k
// ---------------------------------------------------------------------------

describe('over-fetch', () => {
  it('keeps fetching until k allowed results are found', async () => {
    // Half the index is invisible, so a single fetch of k returns k/2.
    const store = { docs: docs(100) };
    const result = await retrieve({
      k: 10,
      source: arraySource(store),
      authorize: allowOwner('a'),
      pageSize: 10,
    });
    expect(result.hits).toHaveLength(10);
    expect(result.hits.every((doc) => doc.owner === 'a')).toBe(true);
    expect(result.complete).toBe(true);
    expect(result.stopped).toBe('filled');
  });

  it('returns results in ranking order', async () => {
    const store = { docs: docs(50) };
    const { hits } = await retrieve({ k: 8, source: arraySource(store), authorize: allowOwner('a') });
    const scores = hits.map((doc) => doc.score);
    expect([...scores].sort((a, b) => b - a)).toEqual(scores);
  });

  it('never returns a denied document', async () => {
    const store = { docs: docs(200) };
    const { hits } = await retrieve({
      k: 25,
      source: arraySource(store),
      authorize: allowOwner('b'),
    });
    expect(hits.every((doc) => doc.owner === 'b')).toBe(true);
  });

  it('reports exhaustion as complete when the index runs out', async () => {
    const store = { docs: docs(6, () => 'a') };
    const result = await retrieve({ k: 100, source: arraySource(store), authorize: allowOwner('a') });
    expect(result.hits).toHaveLength(6);
    expect(result.stopped).toBe('exhausted');
    expect(result.complete).toBe(true);
  });

  it('handles k = 0 without touching the source', async () => {
    const page = vi.fn();
    const result = await retrieve({
      k: 0,
      source: { page } as unknown as CandidateSource<Doc>,
      authorize: allowOwner('a'),
    });
    expect(result.hits).toEqual([]);
    expect(page).not.toHaveBeenCalled();
  });

  it('returns nothing when the user may see nothing', async () => {
    const store = { docs: docs(40, () => 'someone-else') };
    const result = await retrieve({ k: 5, source: arraySource(store), authorize: allowOwner('a') });
    expect(result.hits).toEqual([]);
    expect(result.complete).toBe(true);
    expect(result.denied).toBe(40);
  });
});

// ---------------------------------------------------------------------------
// Paging under mutation
// ---------------------------------------------------------------------------

describe('exactly once', () => {
  it('does not drop a document when one above the window is deleted', async () => {
    // Offset paging shifts every later document up by one, so the one at
    // the boundary is never returned and nothing reports it.
    const store = { docs: docs(30, () => 'a') };
    const source: CandidateSource<Doc> = {
      async page(after, limit) {
        const result = await arraySource(store).page(after, limit);
        // A write lands after the first page is served.
        if (after === null) store.docs = store.docs.filter((doc) => doc.id !== 'd001');
        return result;
      },
    };
    const { hits } = await retrieve({ k: 20, source, authorize: allowOwner('a'), pageSize: 5 });
    expect(new Set(hits.map((doc) => doc.id)).size).toBe(hits.length);
    expect(hits).toHaveLength(20);
  });

  it('does not return a document twice when one is inserted', async () => {
    const store = { docs: docs(30, () => 'a') };
    let inserted = false;
    const source: CandidateSource<Doc> = {
      async page(after, limit) {
        const result = await arraySource(store).page(after, limit);
        if (!inserted) {
          inserted = true;
          store.docs.push({ id: 'zzz', score: 0.999, owner: 'a' });
        }
        return result;
      },
    };
    const { hits } = await retrieve({ k: 15, source, authorize: allowOwner('a'), pageSize: 5 });
    expect(new Set(hits.map((doc) => doc.id)).size).toBe(hits.length);
  });

  it('suppresses an overlap the source hands back', async () => {
    // A score updated mid-scan can legitimately move a document back
    // across the cursor. It must not be authorized or returned twice.
    const all = docs(10, () => 'a');
    let call = 0;
    const source: CandidateSource<Doc> = {
      async page() {
        call++;
        if (call === 1) return { items: all.slice(0, 5), done: false };
        return { items: all.slice(3), done: true };
      },
    };
    const authorize = vi.fn(allowOwner('a'));
    const result = await retrieve({ k: 10, source, authorize });
    expect(result.hits.map((doc) => doc.id)).toEqual(all.map((doc) => doc.id));
    expect(result.duplicatesSuppressed).toBe(2);
    expect(authorize).toHaveBeenCalledTimes(10);
  });

  it('authorizes each document at most once', async () => {
    const store = { docs: docs(40, () => 'a') };
    const authorize = vi.fn(allowOwner('a'));
    const result = await retrieve({ k: 40, source: arraySource(store), authorize, pageSize: 7 });
    expect(authorize).toHaveBeenCalledTimes(result.authorizations);
    expect(new Set(authorize.mock.calls.map(([doc]) => doc.id)).size).toBe(result.authorizations);
  });

  it('breaks score ties by id so a cursor can name a position', async () => {
    // Every tied document is otherwise both before and after the cursor.
    const flat: Doc[] = Array.from({ length: 20 }, (_, i) => ({
      id: `t${String(i).padStart(2, '0')}`,
      score: 0.5,
      owner: 'a',
    }));
    const store = { docs: flat };
    const { hits } = await retrieve({ k: 20, source: arraySource(store), authorize: allowOwner('a'), pageSize: 3 });
    expect(hits.map((doc) => doc.id)).toEqual(flat.map((doc) => doc.id));
  });

  it('stops rather than spinning on a source that keeps returning the same overlap', async () => {
    // Budgets count CANDIDATES, and none are being consumed — so no
    // budget is ever reached and the request simply hangs.
    const repeated = docs(3, () => 'a');
    let calls = 0;
    const source: CandidateSource<Doc> = {
      async page(after) {
        calls++;
        // After the first page every call hands back the same items.
        return { items: repeated, done: false };
      },
    };
    await expect(retrieve({ k: 10, source, authorize: allowOwner('a') })).rejects.toThrow(
      /not making progress/,
    );
    expect(calls).toBeLessThan(10);
  });

  it('tolerates a few churning pages before calling it a stall', async () => {
    const all = docs(6, () => 'a');
    let call = 0;
    const source: CandidateSource<Doc> = {
      async page(after, limit) {
        call++;
        if (call === 2 || call === 3) return { items: all.slice(0, 3), done: false };
        const rest = after ? all.filter((doc) => isAfter(doc, after)) : all;
        return { items: rest.slice(0, limit), done: rest.length <= limit };
      },
    };
    const { hits } = await retrieve({ k: 6, source, authorize: allowOwner('a'), pageSize: 3 });
    expect(hits).toHaveLength(6);
  });

  it('does not call it exhaustion when the source says more results exist', async () => {
    // The source explicitly said otherwise. Reporting completeness here
    // tells the caller the search finished when it did not.
    const source: CandidateSource<Doc> = { async page() { return { items: [], done: false }; } };
    const result = await retrieve({ k: 5, source, authorize: allowOwner('a') });
    expect(result.hits).toEqual([]);
    expect(result.stopped).toBe('stalled');
    expect(result.complete).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// Budgets, and admitting when they bite
// ---------------------------------------------------------------------------

describe('budgets', () => {
  it('says the answer is incomplete when a scan limit stops it', async () => {
    // Seven results with no indication the search was cut short is
    // indistinguishable from there being only seven.
    const store = { docs: docs(1000, (i) => (i < 990 ? 'nobody' : 'a')) };
    const result = await retrieve({
      k: 10,
      source: arraySource(store),
      authorize: allowOwner('a'),
      maxScanned: 50,
    });
    expect(result.complete).toBe(false);
    expect(result.stopped).toBe('scanLimit');
    expect(result.hits.length).toBeLessThan(10);
  });

  it('says the answer is incomplete when an authorization budget stops it', async () => {
    const store = { docs: docs(500, () => 'nobody') };
    const result = await retrieve({
      k: 10,
      source: arraySource(store),
      authorize: allowOwner('a'),
      maxAuthorizations: 20,
    });
    expect(result.stopped).toBe('authorizationLimit');
    expect(result.complete).toBe(false);
    expect(result.authorizations).toBeLessThanOrEqual(20);
  });

  it('hands back a cursor so the caller can resume', async () => {
    const store = { docs: docs(60, () => 'a') };
    const first = await retrieve({ k: 10, source: arraySource(store), authorize: allowOwner('a') });
    const second = await retrieve({
      k: 10,
      source: arraySource(store),
      after: first.cursor ?? undefined,
      authorize: allowOwner('a'),
    });
    expect(second.hits.map((doc) => doc.id)).not.toContain(first.hits[0]!.id);
  });

  it('notices when a resumed scan is walking a different ranking', async () => {
    // A document rescored below the cursor between calls qualifies again
    // and comes back twice — and the second call built a fresh seen-set,
    // so nothing in it can tell.
    const store = { docs: docs(30, () => 'a') };
    const first = await retrieve({ k: 5, source: arraySource(store, 'v1'), authorize: allowOwner('a') });
    expect(first.cursor?.version).toBe('v1');
    const second = await retrieve({
      k: 5,
      source: arraySource(store, 'v2'),
      after: first.cursor ?? undefined,
      authorize: allowOwner('a'),
    });
    expect(second.rankingChanged).toBe(true);
    expect(second.complete).toBe(false);
  });

  it('does not advance the cursor past a candidate it never authorized', async () => {
    // Returning its key as the resume cursor skips it permanently, even
    // though authorizing it might have allowed it.
    const store2 = { docs: docs(10, () => 'a') };
    const result = await retrieve({
      k: 5,
      source: arraySource(store2),
      authorize: allowOwner('a'),
      maxAuthorizations: 0,
    });
    expect(result.stopped).toBe('authorizationLimit');
    expect(result.hits).toEqual([]);
    expect(result.cursor).toBeNull();
    expect(result.scanned).toBe(0);
  });

  it('resumes from the cursor without losing the candidate it stopped on', async () => {
    const store2 = { docs: docs(10, () => 'a') };
    const first = await retrieve({
      k: 10,
      source: arraySource(store2),
      authorize: allowOwner('a'),
      maxAuthorizations: 4,
    });
    expect(first.hits).toHaveLength(4);
    const source = arraySource(store2);
    const second = await retrieve({
      k: 10,
      source: { page: (after, limit) => source.page(after ?? first.cursor, limit) },
      authorize: allowOwner('a'),
    });
    const ids = [...first.hits, ...second.hits].map((doc) => doc.id);
    expect(new Set(ids).size).toBe(10);
  });

  it('counts audits against the authorization ceiling', async () => {
    // A ceiling that audits ignore is not a ceiling.
    const store2 = { docs: docs(20, () => 'a') };
    const result = await retrieve({
      k: 10,
      source: arraySource(store2),
      authorize: allowOwner('a'),
      prefilter: () => 'excluded',
      auditEvery: 1,
      maxAuthorizations: 3,
    });
    expect(result.authorizations).toBeLessThanOrEqual(3);
    expect(result.stopped).toBe('authorizationLimit');
  });

  it('stops claiming completeness when the ranking changed underneath it', async () => {
    // A keyset cursor holds a score, and scores move. Rescore a document
    // from below the cursor to above it and it is never returned — while
    // the scan fills k and calls itself the top-k.
    const store2 = { docs: docs(20, () => 'a') };
    let call = 0;
    const inner = arraySource(store2);
    const source: CandidateSource<Doc> = {
      async page(after, limit) {
        const page = await inner.page(after, limit);
        return { ...page, version: ++call <= 1 ? 'v1' : 'v2' };
      },
    };
    const result = await retrieve({ k: 20, source, authorize: allowOwner('a'), pageSize: 5 });
    expect(result.rankingChanged).toBe(true);
    expect(result.complete).toBe(false);
  });

  it('will not claim completeness when no page said which ranking it came from', async () => {
    // Absence of evidence is not evidence. A source that never sends a
    // version leaves rankingChanged false while a promoted document is
    // silently never returned.
    const store2 = { docs: docs(20, () => 'a') };
    const result = await retrieve({
      k: 20,
      source: arraySource(store2, null),
      authorize: allowOwner('a'),
      pageSize: 5,
    });
    expect(result.hits).toHaveLength(20);
    expect(result.rankingUnverified).toBe(true);
    expect(result.complete).toBe(false);
  });

  it('accepts a single done page without a version', async () => {
    // One page that reported `done` never had a second ranking to
    // disagree with.
    const store2 = { docs: docs(5, () => 'a') };
    const result = await retrieve({
      k: 5,
      source: arraySource(store2, null),
      authorize: allowOwner('a'),
      pageSize: 50,
    });
    expect(result.rankingUnverified).toBe(false);
    expect(result.complete).toBe(true);
  });

  it('stays complete when the ranking held still', async () => {
    const store2 = { docs: docs(10, () => 'a') };
    const inner = arraySource(store2);
    const source: CandidateSource<Doc> = {
      async page(after, limit) {
        return { ...(await inner.page(after, limit)), version: 'v1' };
      },
    };
    const result = await retrieve({ k: 10, source, authorize: allowOwner('a'), pageSize: 3 });
    expect(result.rankingChanged).toBe(false);
    expect(result.complete).toBe(true);
  });

  it('validates the authorization ceiling like every other budget', async () => {
    // NaN makes the comparison permanently false, so the ceiling vanishes.
    const store2 = { docs: docs(10) };
    for (const bad of [NaN, 1.5, -1, Infinity]) {
      await expect(
        retrieve({
          k: 5,
          source: arraySource(store2),
          authorize: allowOwner('a'),
          maxAuthorizations: bad,
        }),
      ).rejects.toThrow(/maxAuthorizations must be a non-negative integer/);
    }
  });

  it('never exceeds the scan budget it was given', async () => {
    const store = { docs: docs(400, () => 'nobody') };
    const result = await retrieve({
      k: 5,
      source: arraySource(store),
      authorize: allowOwner('a'),
      maxScanned: 33,
      pageSize: 25,
    });
    expect(result.scanned).toBeLessThanOrEqual(33);
  });
});

// ---------------------------------------------------------------------------
// The asymmetry
// ---------------------------------------------------------------------------

describe('ACL asymmetry', () => {
  const store = { docs: docs(60) };

  it('lets a permissive prefilter through harmlessly', async () => {
    // Extra candidates arrive and the authorizer denies them.
    const loose: Prefilter<Doc> = () => 'possible';
    const result = await retrieve({
      k: 10,
      source: arraySource(store),
      authorize: allowOwner('a'),
      prefilter: loose,
    });
    expect(result.hits.every((doc) => doc.owner === 'a')).toBe(true);
    expect(result.prefiltered).toBe(0);
  });

  it('saves authorization calls when the prefilter agrees', async () => {
    const matching: Prefilter<Doc> = (doc) => (doc.owner === 'a' ? 'possible' : 'excluded');
    const authorize = vi.fn(allowOwner('a'));
    const result = await retrieve({
      k: 10,
      source: arraySource(store),
      authorize,
      prefilter: matching,
    });
    expect(result.hits).toHaveLength(10);
    expect(result.authorizations).toBe(10);
    expect(result.prefiltered).toBeGreaterThan(0);
    // Exclusions were made and never checked, so this cannot be certified
    // as the real top-k however cheap it was.
    expect(result.complete).toBe(false);
  });

  it('finds a prefilter that drifted too strict', async () => {
    // The failure that leaves no trace: the document never reaches the
    // authorizer, so nothing anywhere records that it was dropped.
    const tooStrict: Prefilter<Doc> = (doc) => (doc.id === 'd000' ? 'possible' : 'excluded');
    const result = await retrieve({
      k: 10,
      source: arraySource(store),
      authorize: allowOwner('a'),
      prefilter: tooStrict,
      auditEvery: 1,
    });
    expect(result.violations.length).toBeGreaterThan(0);
    expect(result.violations.every((each) => each.document.owner === 'a')).toBe(true);
    // The audit only samples. One confirmed violation means the ones it
    // did NOT sample could outrank everything returned.
    expect(result.complete).toBe(false);
  });

  it('admits that a prefilter-only audit cannot see index exclusions', async () => {
    // A document the SEARCH BACKEND excluded never reaches this process,
    // so no callback here can sample it.
    const result = await retrieve({
      k: 5,
      source: arraySource(store),
      authorize: allowOwner('a'),
      prefilter: () => 'possible',
      auditEvery: 1,
    });
    expect(result.auditScope).toBe('prefilter');
  });

  it('finds documents the INDEX excluded, given a widened source', async () => {
    const everything = docs(20, () => 'a');
    // The index applies a stale ACL and hides half of them.
    const indexView = { docs: everything.filter((_, i) => i % 2 === 0) };
    const result = await retrieve({
      k: 20,
      source: arraySource(indexView),
      auditSource: arraySource({ docs: everything }),
      authorize: allowOwner('a'),
      auditEvery: 1,
    });
    expect(result.auditScope).toBe('index');
    expect(result.violations.length).toBeGreaterThan(0);
    expect(result.complete).toBe(false);
  });

  it('admits when the audit ran out of budget before covering the range', async () => {
    // Returning silently here claims the index-side ACL was verified when
    // the audit never ran.
    const everything = docs(20, () => 'a');
    const indexView = { docs: everything.filter((_, i) => i % 2 === 0) };
    const result = await retrieve({
      k: 3,
      source: arraySource(indexView),
      auditSource: arraySource({ docs: everything }),
      authorize: allowOwner('a'),
      auditEvery: 1,
      maxAuthorizations: 3,
    });
    expect(result.auditScope).toBe('index-partial');
    expect(result.complete).toBe(false);
  });

  it('admits when the widened source stalls', async () => {
    const everything = docs(10, () => 'a');
    const stalling: CandidateSource<Doc> = { async page() { return { items: [], done: false }; } };
    const result = await retrieve({
      k: 10,
      source: arraySource({ docs: everything }),
      auditSource: stalling,
      authorize: allowOwner('a'),
      auditEvery: 1,
    });
    expect(result.auditScope).toBe('index-partial');
    expect(result.complete).toBe(false);
  });

  it('reports no violation when the index hides nothing it should not', async () => {
    const everything = docs(20);
    const indexView = { docs: everything.filter((doc) => doc.owner === 'a') };
    const result = await retrieve({
      k: 20,
      source: arraySource(indexView),
      auditSource: arraySource({ docs: everything }),
      authorize: allowOwner('a'),
      auditEvery: 1,
    });
    expect(result.violations).toEqual([]);
    expect(result.complete).toBe(true);
  });

  it('will not certify the top-k when exclusions went unsampled', async () => {
    // Sampling finds a broken prefilter; it does not certify a working
    // one. The top-ranked allowed document can sit at an unsampled
    // exclusion while a lower-ranked one fills the last slot.
    const result = await retrieve({
      k: 5,
      source: arraySource(store),
      authorize: allowOwner('a'),
      prefilter: (doc) => (doc.owner === 'a' ? 'possible' : 'excluded'),
      auditEvery: 4,
    });
    expect(result.violations).toEqual([]);
    expect(result.recallVerified).toBe(false);
    expect(result.complete).toBe(false);
  });

  it('certifies the top-k when every exclusion was checked', async () => {
    const result = await retrieve({
      k: 5,
      source: arraySource(store),
      authorize: allowOwner('a'),
      prefilter: (doc) => (doc.owner === 'a' ? 'possible' : 'excluded'),
      auditEvery: 1,
    });
    expect(result.recallVerified).toBe(true);
    expect(result.complete).toBe(true);
  });

  it('will not certify when a prefilter excluded without any audit', async () => {
    const result = await retrieve({
      k: 5,
      source: arraySource(store),
      authorize: allowOwner('a'),
      prefilter: (doc) => (doc.owner === 'a' ? 'possible' : 'excluded'),
    });
    expect(result.prefiltered).toBeGreaterThan(0);
    expect(result.recallVerified).toBe(false);
    expect(result.complete).toBe(false);
  });

  it('bounds the widened audit by the scan budget', async () => {
    // The widened source has no ACL filter, so a small maxScanned with an
    // unbounded audit is a small query with a large one behind it.
    // The index shows four documents spread across the whole ranking, so
    // the scan's range is wide even though it consumed almost nothing.
    const everything = docs(400, () => 'a');
    const indexView = { docs: everything.filter((_, i) => i % 100 === 0) };
    let auditPages = 0;
    const inner = arraySource({ docs: everything });
    const result = await retrieve({
      k: 4,
      source: arraySource(indexView),
      auditSource: {
        page(after, limit) {
          auditPages++;
          return inner.page(after, limit);
        },
      },
      authorize: allowOwner('a'),
      auditEvery: 1,
      maxAuditScanned: 20,
    });
    expect(result.auditScope).toBe('index-partial');
    expect(auditPages).toBeLessThan(10);
  });

  it('will not certify an audit that walked a different ranking', async () => {
    const everything = docs(20, () => 'a');
    const indexView = { docs: everything.filter((_, i) => i % 2 === 0) };
    const result = await retrieve({
      k: 10,
      source: arraySource(indexView, 'v1'),
      auditSource: arraySource({ docs: everything }, 'v9'),
      authorize: allowOwner('a'),
      auditEvery: 1,
    });
    expect(result.auditScope).toBe('index-partial');
    expect(result.complete).toBe(false);
  });

  it('will not certify coverage against an audit source that said nothing', async () => {
    // `{ items: [], done: true }` says nothing about the range. Calling
    // that complete coverage certifies recall against a source that was
    // never read.
    const everything = docs(20, () => 'a');
    const result = await retrieve({
      k: 5,
      source: arraySource({ docs: everything }),
      auditSource: { async page() { return { items: [], done: true }; } },
      authorize: allowOwner('a'),
      auditEvery: 1,
    });
    expect(result.auditScope).toBe('index-partial');
    expect(result.recallVerified).toBe(false);
    expect(result.complete).toBe(false);
  });

  it('will not certify coverage from an audit source that ends early', async () => {
    const everything = docs(40, () => 'a');
    const short = { docs: everything.slice(0, 3) };
    const result = await retrieve({
      k: 20,
      source: arraySource({ docs: everything }),
      auditSource: arraySource(short),
      authorize: allowOwner('a'),
      auditEvery: 1,
    });
    expect(result.auditScope).toBe('index-partial');
    expect(result.complete).toBe(false);
  });

  it('validates the widened audit ceiling', async () => {
    const everything = docs(10, () => 'a');
    for (const bad of [NaN, -1, 2.5, Infinity]) {
      await expect(
        retrieve({
          k: 5,
          source: arraySource({ docs: everything }),
          auditSource: arraySource({ docs: everything }),
          authorize: allowOwner('a'),
          auditEvery: 1,
          maxAuditScanned: bad,
        }),
      ).rejects.toThrow(/maxAuditScanned must be a non-negative integer/);
    }
  });

  it('reports no violation when the prefilter is correct', async () => {
    const correct: Prefilter<Doc> = (doc) => (doc.owner === 'a' ? 'possible' : 'excluded');
    const result = await retrieve({
      k: 10,
      source: arraySource(store),
      authorize: allowOwner('a'),
      prefilter: correct,
      auditEvery: 1,
    });
    expect(result.violations).toEqual([]);
  });

  it('audits deterministically, so a violation reproduces', async () => {
    const tooStrict: Prefilter<Doc> = () => 'excluded';
    const run = () =>
      retrieve({
        k: 10,
        source: arraySource(store),
        authorize: allowOwner('a'),
        prefilter: tooStrict,
        auditEvery: 5,
        maxScanned: 40,
      });
    const first = await run();
    const second = await run();
    expect(first.violations.map((each) => each.document.id)).toEqual(
      second.violations.map((each) => each.document.id),
    );
    expect(first.violations.length).toBeGreaterThan(0);
  });

  it('rejects a prefilter that answers in the authorizer\'s vocabulary', async () => {
    const confused = (() => 'allow') as unknown as Prefilter<Doc>;
    await expect(
      retrieve({ k: 5, source: arraySource(store), authorize: allowOwner('a'), prefilter: confused }),
    ).rejects.toThrow(/only "possible" or "excluded"/);
  });

  it('rejects an authorizer that answers in the prefilter\'s vocabulary', async () => {
    const confused = (async () => 'possible') as unknown as Authorizer<Doc>;
    await expect(
      retrieve({ k: 5, source: arraySource(store), authorize: confused }),
    ).rejects.toThrow(/only "allow" or "deny"/);
  });
});

// ---------------------------------------------------------------------------
// Contract violations
// ---------------------------------------------------------------------------

describe('rejections', () => {
  const store = { docs: docs(20) };

  it('surfaces an authorizer failure rather than guessing', async () => {
    // Treated as deny it is a silent recall collapse; as allow it is a
    // leak. Neither is this module's decision.
    const source = arraySource(store);
    await expect(
      retrieve({ k: 5, source, authorize: async () => { throw new Error('acl service down'); } }),
    ).rejects.toThrow(/authorizer failed.*acl service down/i);
  });

  it('rejects an out-of-order page', async () => {
    const source: CandidateSource<Doc> = {
      async page() {
        return { items: [{ id: 'a', score: 0.1, owner: 'a' }, { id: 'b', score: 0.9, owner: 'a' }], done: true };
      },
    };
    await expect(retrieve({ k: 5, source, authorize: allowOwner('a') })).rejects.toThrow(
      /out of ranking order/,
    );
  });

  it('rejects a non-finite score', async () => {
    const source: CandidateSource<Doc> = {
      async page() {
        return { items: [{ id: 'a', score: NaN, owner: 'a' }], done: true };
      },
    };
    await expect(retrieve({ k: 5, source, authorize: allowOwner('a') })).rejects.toThrow(
      /non-finite score/,
    );
  });

  it('rejects a candidate with no id', async () => {
    const source: CandidateSource<Doc> = {
      async page() {
        return { items: [{ id: '', score: 1, owner: 'a' }], done: true };
      },
    };
    await expect(retrieve({ k: 5, source, authorize: allowOwner('a') })).rejects.toThrow(/no id/);
  });

  it('rejects a malformed page', async () => {
    const source = { async page() { return { done: true } as never; } };
    await expect(retrieve({ k: 5, source, authorize: allowOwner('a') })).rejects.toThrow(
      /without an items array/,
    );
  });

  it('rejects nonsensical options', async () => {
    const source = arraySource(store);
    await expect(retrieve({ k: -1, source, authorize: allowOwner('a') })).rejects.toThrow(
      /non-negative integer/,
    );
    await expect(
      retrieve({ k: 5, source: {} as unknown as CandidateSource<Doc>, authorize: allowOwner('a') }),
    ).rejects.toThrow(/page\(\) method/);
    await expect(
      retrieve({ k: 5, source, authorize: undefined as unknown as Authorizer<Doc> }),
    ).rejects.toThrow(/authorize\(\) function/);
  });

  it('orders equal scores by id, descending by score', () => {
    expect(compare({ id: 'a', score: 1 }, { id: 'b', score: 2 })).toBeGreaterThan(0);
    expect(compare({ id: 'a', score: 1 }, { id: 'b', score: 1 })).toBeLessThan(0);
    expect(isAfter({ id: 'b', score: 1 }, { id: 'a', score: 1 })).toBe(true);
    expect(isAfter({ id: 'a', score: 1 }, { id: 'b', score: 1 })).toBe(false);
  });

  it('carries a code on every error', async () => {
    try {
      await retrieve({ k: -1, source: arraySource(store), authorize: allowOwner('a') });
      expect.unreachable();
    } catch (error) {
      expect((error as RetrievalError).code).toBe('badArgs');
    }
  });
});
