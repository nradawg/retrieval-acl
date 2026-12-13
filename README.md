# retrieval-acl

Fill top-k with what the user may see, and be honest about whether that's really the top-k.

```ts
import { retrieve } from 'retrieval-acl';

const { hits, complete, stopped } = await retrieve({
  k: 10,
  source,                                   // pages by KEY, not by offset
  authorize: (doc) => acl.check(user, doc), // 'allow' | 'deny'
  prefilter: (doc) => index.maySee(doc),    // 'possible' | 'excluded'
  auditEvery: 20,
});
```

## Ask for k, get three

Half the index is invisible to this user, so a single fetch of k returns k/2. The fix is to over-fetch: pull candidates, authorize, keep pulling until k slots are full. Two things that loop has to get right, and both fail quietly.

## Offset paging is wrong the moment anything is written

`search(query, offset, limit)` is the obvious interface. Delete one document ranked above the window and every later one shifts up by one, so page two starts where page one ended **minus one** — and that document is never returned. Insert one and page two repeats a document page one already showed.

Neither raises anything. The caller gets nine results where ten were available, or the same document twice, and reads both as the index's opinion rather than a paging bug.

So the position is a **key**, not a count: the score and id of the last candidate examined. "Everything ranked after this one" means the same thing whatever happens to the documents ranked before it.

The id tiebreak is not cosmetic. Scores collide constantly, and a cursor carrying only a score cannot say *which* of the tied documents it stopped at — every one of them is both before and after it.

## The ACL staleness asymmetry, made non-invertible

The index has a filter, because filtering a million vectors in the application is not a plan. It is built from an ACL snapshot and it is always a little stale. The staleness is not symmetric:

- **More permissive than the authorizer is harmless.** Extra candidates arrive, the authorizer denies them, nothing leaks. It costs a few authorization calls.
- **More restrictive is a silent recall bug.** A document the user is entitled to see never enters the candidate set, so the authorizer never sees it, so nothing anywhere records that it was dropped. The answer is quietly worse and no log says why.

So the two checks do not share a vocabulary:

```ts
type Prefilter<D>  = (doc: D) => 'possible' | 'excluded';
type Authorizer<D> = (doc: D) => Promise<'allow' | 'deny'>;
```

Neither type satisfies the other — different literals, one returns a promise — so swapping them is a compile error rather than something a reviewer has to catch.

## What `complete` actually promises

`complete: true` means *this is the real top-k*. It is false whenever anything could have been missed, and the list of ways is longer than it looks:

| Condition | Why it disqualifies |
|---|---|
| A budget stopped the scan | Seven results with no indication the search was cut short is indistinguishable from there being only seven |
| Any exclusion went unaudited | The unsampled one could be the highest-ranked document the user was entitled to |
| A confirmed recall violation | The audit only samples; the ones it did not sample could outrank everything returned |
| The source reported its ranking changing | A promoted document is no longer "after the cursor" and is never returned |
| A multi-page scan where no page carried a version | Absence of evidence, not evidence of absence |
| Index auditing was asked for and did not finish | Certifying a guarantee that was not checked |

Sampling finds a broken prefilter. It does not certify a working one — so with `auditEvery: 4`, `violations` staying empty proves nothing, and `recallVerified` says so.

## The audit needs a widened source, or it is auditing the wrong half

`auditEvery` sends every Nth excluded candidate to the authorizer anyway. Deterministic rather than random, so a violation reproduces.

But an application-side prefilter is the half that was never the problem. A document the **search backend** excluded never reaches this process, so no callback here can sample it. Verifying that half needs `auditSource` — a source that pages *without* the index-side ACL applied:

```ts
const { violations, auditScope } = await retrieve({
  source: index.search(query, { acl: user }),
  auditSource: index.search(query, { acl: null }),  // privileged
  auditEvery: 50,
});
```

`auditScope` reports what was actually reached: `'none'`, `'prefilter'`, `'index'`, or `'index-partial'` when the audit ran out of budget, stalled, or never reached the boundary the scan covered. The widened source is only ever used to *ask* the authorizer — never to return a document — and it gets its own scan ceiling, because a source with no ACL filter can hold far more candidates than the filtered one.

## Feeding it real hits

`retrieve()` wants `{ id, score }`. Retrieval stacks return other things, so `adaptHits` and `sourceFromHits` accept LangChain `[Document, score]` tuples, LlamaIndex `{ node, score }`, and flat vector store matches with `metadata` or `payload`:

```ts
import { retrieve, sourceFromHits, metadataAuthorizer } from 'retrieval-acl';

const source = sourceFromHits(await store.similaritySearchWithScore(query, 200));
const { hits } = await retrieve({
  k: 10,
  source,
  authorize: metadataAuthorizer({ field: 'allowed', principals: [user.id, ...user.groups] }),
});
hits.map((hit) => hit.raw);   // the original framework objects
source.rejected;              // hits with no usable id or score, and why
```

Both halves fail closed. A hit with no id or a non-finite score is listed on `rejected` and never ranked; no id is invented. `metadataAuthorizer` allows only when the field is a string or an all-string array naming a principal the caller holds. Missing metadata, a missing field, a wrong type, an empty list, or a getter that throws is `deny`. There is no wildcard.

`metadataAuthorizer` trusts whatever the index stored. Use it when the metadata is the source of truth; otherwise keep calling your real ACL service in `authorize`.

## Errors, not guesses

An authorizer that throws is not caught and converted. Treated as `deny` it turns an outage into a silent recall collapse; treated as `allow` it turns one into a leak. Neither is this module's decision to make.

A source that returns results out of ranking order, a non-finite score, or the same overlap forever is a contract failure and says so — "after this key" cannot describe a suffix of results that are not sorted, and a source consuming no candidates while claiming more would hang the request without ever reaching a budget.

## Known limitations

**Exactly-once holds within a call.** Across calls the seen-set is gone, so a document rescored below the cursor between calls qualifies again and comes back twice. Passing the returned cursor to `after` at least *detects* it — the cursor carries the ranking version, and a resumed scan walking a different one stops claiming completeness.

**Rescoring is undetectable without a version.** If the source never reports one, a document promoted from below the cursor to above it is silently never returned. That is why an unversioned multi-page scan is never `complete`.

**`recallVerified` says nothing about a filter it was not shown.** With no prefilter and no `auditSource`, nothing was excluded *in this process* — the index's own filter was not looked at.

**The audit reads past the index's permission filter.** `auditSource` is privileged by construction. It is used only to ask the authorizer, but supplying it means handing this module a capability the query itself does not have.

## What the adversarial review caught

Five rounds. Almost every finding was the same shape — a guarantee reported as verified when it had not been:

- A page of nothing but duplicates advanced no cursor and consumed no budget, so a source returning the same overlap forever made the request hang rather than hit any limit.
- The authorization ceiling advanced the cursor *past* the candidate it refused to authorize, so resuming skipped it permanently.
- The audit spent authorizations without counting them against the ceiling it was supposed to respect.
- An empty audit source returning `done: true` certified full coverage of a range it had never read.
- Repeated empty pages with `done: false` were reported as exhaustion — the source explicitly said otherwise.
- `maxAuthorizations: NaN` made every comparison false, removing the ceiling entirely.

## Test

```bash
npm install
npm test   # 67 tests: mutation during paging, budgets, audit coverage, ranking versions, adapters
```

## License

MIT
