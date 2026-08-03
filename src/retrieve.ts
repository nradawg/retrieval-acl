/**
 * The over-fetch loop: fill k allowed results without leaking a denied one.
 *
 * Ask for k, authorize them, and you get however many of the k the user
 * could see — three, sometimes zero. So you over-fetch: pull candidates,
 * authorize, and keep pulling until k slots are full.
 *
 * Two things that loop has to get right and usually does not.
 *
 * EXACTLY ONCE over candidates. The index is live; documents are written
 * while the loop is running. Offset paging silently drops and repeats
 * under that (see cursor.ts), and even keyset paging can hand back an
 * overlap when a score is updated mid-scan. Authorizing the same document
 * twice is a wasted call; RETURNING it twice is a visible bug, and both
 * are prevented by remembering what has been seen rather than by trusting
 * the source.
 *
 * TELLING THE TRUTH WHEN IT STOPS EARLY. Every over-fetch loop needs a
 * budget or a hostile ACL turns one query into a full index scan. But
 * returning seven results out of a requested ten, with no indication that
 * the search was cut short, is indistinguishable from there being only
 * seven — and the caller renders "3 results" as though that were the
 * answer.
 */

import { assertOrdered, compare, cursorOf, isAfter, type Cursor } from './cursor.js';
import {
  RetrievalError,
  type AuditScope,
  type Authorizer,
  type Prefilter,
  type RecallViolation,
  type Scored,
  type StopReason,
} from './types.js';

export interface Page<D extends Scored> {
  items: D[];
  /** True when nothing ranks after these items. */
  done: boolean;
  /**
   * An opaque token identifying the ranking these items came from.
   *
   * A keyset cursor holds a score, and scores move. Rescore a document
   * from below the cursor to above it and it is no longer "after" the
   * cursor, so it is never returned — while the scan happily fills k and
   * calls itself complete. Nothing in this process can detect that; only
   * the index knows its ranking changed. When the source reports a
   * version and it changes mid-scan, the result stops claiming to be the
   * true top-k.
   */
  version?: string | number;
}

export interface CandidateSource<D extends Scored> {
  /**
   * Candidates ranked strictly after `after`, in ranking order.
   *
   * `after` is a key, never a count. See cursor.ts.
   */
  page(after: Cursor | null, limit: number): Promise<Page<D>>;
}

export interface RetrieveOptions<D extends Scored> {
  /** How many ALLOWED results the caller wants. */
  k: number;
  source: CandidateSource<D>;
  /** The authoritative check. */
  authorize: Authorizer<D>;
  /** The index-side check. May over-include; may never under-include. */
  prefilter?: Prefilter<D>;
  /** Candidates per source call. Defaults to 4k, bounded. */
  pageSize?: number;
  /**
   * Resume from a cursor a previous call returned.
   *
   * Exactly-once holds WITHIN a call. Across calls the seen-set is gone,
   * so a document rescored below the cursor between calls qualifies again
   * and comes back twice. If the cursor carries a version and the source
   * reports a different one, the result says so rather than pretending.
   */
  after?: Cursor;
  /** Ceiling on candidates examined before giving up. */
  maxScanned?: number;
  /**
   * Ceiling on candidates the widened audit may examine.
   *
   * Defaults to whatever is left of `maxScanned`. The widened source has
   * no ACL filter, so it can hold far more candidates than the main one —
   * a small `maxScanned` with an unbounded audit is a small query with a
   * large one hidden behind it.
   */
  maxAuditScanned?: number;
  /** Ceiling on authorizer calls, which are the expensive ones. */
  maxAuthorizations?: number;
  /**
   * A source that pages WITHOUT the index-side ACL applied.
   *
   * Without this the audit is confined to the application-side prefilter,
   * which is the half that was never the problem. The dangerous filter is
   * the one in the search backend: a document it excludes never reaches
   * this process, so no callback here can sample it, and the retrieval
   * returns fewer or lower-ranked hits with zero violations reported.
   *
   * Supplying it is a privileged operation — it reads past the index's own
   * permission filter — and it is only ever used to ASK the authorizer,
   * never to return a document.
   */
  auditSource?: CandidateSource<D>;
  /**
   * Send every Nth prefilter-excluded candidate to the authorizer anyway.
   *
   * The only way to notice the asymmetry breaking. A prefilter that has
   * gone too restrictive drops documents the user may see, and because
   * they never reach the authorizer nothing anywhere records it — the
   * answers are just quietly worse. Deterministic rather than random, so a
   * violation reproduces.
   */
  auditEvery?: number;
}

export interface RetrieveResult<D extends Scored> {
  /** Up to k allowed documents, in ranking order. */
  hits: D[];
  /**
   * True when the answer is the real top-k: either k slots filled, or the
   * source ran out. False means a budget stopped the search, and the
   * caller is holding a partial answer that LOOKS complete.
   */
  complete: boolean;
  stopped: StopReason;
  /** Distinct candidates examined. */
  scanned: number;
  /** Authorizer calls made. */
  authorizations: number;
  /** Candidates the source returned that had already been seen. */
  duplicatesSuppressed: number;
  /** Candidates the prefilter excluded. */
  prefiltered: number;
  /** Candidates the authorizer denied. */
  denied: number;
  /** Prefilter exclusions the audit found the authorizer would allow. */
  violations: RecallViolation<D>[];
  /** How far the audit could see. See {@link AuditScope}. */
  auditScope: AuditScope;
  /** True when the source reported its ranking changing mid-scan. */
  rankingChanged: boolean;
  /**
   * Every exclusion this retrieval made or observed was put to the
   * authorizer.
   *
   * Sampling finds a broken prefilter; it does not certify a working one.
   * With `auditEvery: 4`, the top-ranked allowed document can sit at an
   * unsampled exclusion, a lower-ranked one fills the last slot, and
   * `violations` stays empty — so the absence of violations is not
   * evidence that the answer is the real top-k.
   *
   * With no prefilter and no `auditSource` nothing was excluded in this
   * process, so this is true — and says nothing about the index's own
   * filter, which was not looked at.
   */
  recallVerified: boolean;
  /**
   * True when a multi-page scan could not confirm the ranking held still.
   *
   * `version` is optional, and a source that never sends one — or sends
   * one on every page except the one where the ranking moved — leaves
   * `rankingChanged` false while a document promoted from below the cursor
   * to above it is silently never returned. Absence of evidence is not
   * evidence here, so it is reported separately rather than folded into
   * "nothing changed".
   */
  rankingUnverified: boolean;
  /** Where to resume, if the caller wants the next page of allowed results. */
  cursor: Cursor | null;
}

const MAX_PAGE = 10_000;

function positiveInt(value: unknown, name: string): number {
  if (!Number.isSafeInteger(value) || (value as number) < 0) {
    throw new RetrievalError(`${name} must be a non-negative integer, got ${value}`, 'badArgs');
  }
  return value as number;
}

/**
 * Fill k allowed results.
 *
 * Every document returned has been through `authorize` in this call. The
 * prefilter can only reduce work; it is never what makes a result visible.
 */
export async function retrieve<D extends Scored>(
  options: RetrieveOptions<D>,
): Promise<RetrieveResult<D>> {
  const k = positiveInt(options.k, 'k');
  if (typeof options.source?.page !== 'function') {
    throw new RetrievalError('A source with a page() method is required', 'badArgs');
  }
  if (typeof options.authorize !== 'function') {
    throw new RetrievalError('An authorize() function is required', 'badArgs');
  }
  const pageSize = Math.min(
    MAX_PAGE,
    Math.max(1, options.pageSize ?? Math.max(k * 4, 10)),
  );
  const maxScanned = options.maxScanned ?? Math.max(k * 100, 1_000);
  const maxAuthorizations =
    options.maxAuthorizations === undefined
      ? Number.POSITIVE_INFINITY
      : positiveInt(options.maxAuthorizations, 'maxAuthorizations');
  const auditEvery = options.auditEvery ?? 0;
  positiveInt(maxScanned, 'maxScanned');
  if (auditEvery !== 0) positiveInt(auditEvery, 'auditEvery');

  const hits: D[] = [];
  const violations: RecallViolation<D>[] = [];
  const seen = new Set<string>();
  let cursor: Cursor | null = options.after ?? null;
  const resumedFrom = options.after?.version;
  let scanned = 0;
  let authorizations = 0;
  let duplicatesSuppressed = 0;
  let prefiltered = 0;
  let denied = 0;
  let excludedCount = 0;
  let stopped: StopReason = 'exhausted';
  let version: string | number | undefined;
  let rankingChanged = false;
  let pagesRead = 0;
  let pagesVersioned = 0;
  let auditScope: AuditScope =
    auditEvery === 0 ? 'none' : options.auditSource ? 'index' : 'prefilter';
  let prefilterAudits = 0;
  let indexRecallVerified = true;

  if (k === 0) {
    return {
      hits, complete: true, stopped: 'filled', scanned, authorizations,
      duplicatesSuppressed, prefiltered, denied, violations, cursor,
      auditScope, rankingChanged, rankingUnverified: false, recallVerified: true,
    };
  }

  const authorize = async (document: D): Promise<'allow' | 'deny'> => {
    authorizations++;
    let verdict: 'allow' | 'deny';
    try {
      verdict = await options.authorize(document);
    } catch (cause) {
      // Never swallowed. An authorizer that throws and is treated as
      // "deny" turns an outage into a silent recall collapse; treated as
      // "allow" it turns one into a leak. Neither is a decision this
      // module gets to make.
      throw new RetrievalError(
        `The authorizer failed on ${JSON.stringify(document.id)}: ` +
          `${cause instanceof Error ? cause.message : String(cause)}`,
        'authorizerFailed',
      );
    }
    if (verdict !== 'allow' && verdict !== 'deny') {
      throw new RetrievalError(
        `The authorizer returned ${JSON.stringify(verdict)} for ` +
          `${JSON.stringify(document.id)}; only "allow" or "deny" are answers`,
        'authorizerFailed',
      );
    }
    return verdict;
  };

  /** Consecutive pages that advanced nothing, before calling it a stall. */
  let stalledPages = 0;
  const STALL_LIMIT = 3;

  scanning: while (true) {
    const page: Page<D> = await options.source.page(cursor, pageSize);
    if (!page || !Array.isArray(page.items)) {
      throw new RetrievalError('The source returned a page without an items array', 'sourceContract');
    }
    assertOrdered(page.items, cursor);
    pagesRead++;
    if (page.version !== undefined) {
      pagesVersioned++;
      if (version === undefined) version = page.version;
      else if (page.version !== version) rankingChanged = true;
      // The cursor was taken from a different ranking than the one being
      // walked now, so "after this position" no longer means what it meant.
      if (resumedFrom !== undefined && page.version !== resumedFrom) rankingChanged = true;
    }
    let consumed = 0;

    for (const document of page.items) {
      // Overlap is not the source misbehaving — a score updated mid-scan
      // can legitimately move a document back across the cursor. It just
      // must not be counted, authorized, or returned twice.
      if (seen.has(document.id) || (cursor && !isAfter(document, cursor))) {
        duplicatesSuppressed++;
        continue;
      }

      const visibility = options.prefilter ? options.prefilter(document) : 'possible';
      if (visibility !== 'possible' && visibility !== 'excluded') {
        throw new RetrievalError(
          `The prefilter returned ${JSON.stringify(visibility)} for ` +
            `${JSON.stringify(document.id)}; only "possible" or "excluded" are answers`,
          'badArgs',
        );
      }

      const audited = visibility === 'excluded' && auditEvery > 0 && (excludedCount + 1) % auditEvery === 0;
      const needsAuthorization = visibility === 'possible' || audited;

      // Checked BEFORE the candidate is consumed. Marking it seen and
      // advancing the cursor past a candidate that was never authorized
      // returns a resume key that skips it — permanently, and silently,
      // even though authorizing it might have allowed it.
      if (needsAuthorization && authorizations >= maxAuthorizations) {
        stopped = 'authorizationLimit';
        break scanning;
      }

      seen.add(document.id);
      scanned++;
      consumed++;
      cursor = cursorOf(document, version);

      if (visibility === 'excluded') {
        prefiltered++;
        excludedCount++;
        // The audit exists to make a broken asymmetry attributable — but
        // it spends the same budget as any other authorization, and a
        // ceiling that audits ignore is not a ceiling.
        if (audited) {
          prefilterAudits++;
          if ((await authorize(document)) === 'allow') violations.push({ document, scanned });
        }
      } else if ((await authorize(document)) === 'allow') {
        hits.push(document);
        if (hits.length >= k) {
          stopped = 'filled';
          break scanning;
        }
      } else {
        denied++;
      }

      if (scanned >= maxScanned) {
        stopped = 'scanLimit';
        break scanning;
      }
    }

    if (page.done) {
      stopped = 'exhausted';
      break;
    }
    if (consumed === 0) {
      // Nothing advanced. A source that keeps returning the same overlap
      // with `done: false` never reaches any budget, because budgets count
      // candidates and none are being consumed — the request just hangs.
      // Some churn is legitimate, so a few of these are tolerated.
      if (++stalledPages > STALL_LIMIT) {
        if (page.items.length === 0) {
          // NOT exhaustion. The source explicitly said more results exist;
          // reporting completeness here tells the caller the search
          // finished when the source said the opposite.
          stopped = 'stalled';
          break;
        }
        throw new RetrievalError(
          `The source returned ${STALL_LIMIT + 1} consecutive pages containing nothing after the ` +
            `cursor (${JSON.stringify(cursor?.id ?? null)}) while reporting more results. ` +
            'It is not making progress, so the scan would never end.',
          'sourceContract',
        );
      }
    } else {
      stalledPages = 0;
    }
  }

  if (options.auditSource && auditEvery > 0) {
    const outcome = cursor
      ? await auditIndexExclusions(options, {
          seen,
          until: cursor,
          pageSize,
          authorize,
          violations,
          remaining: () => maxAuthorizations - authorizations,
          scanBudget:
            options.maxAuditScanned === undefined
              ? Math.max(0, maxScanned - scanned)
              : positiveInt(options.maxAuditScanned, 'maxAuditScanned'),
          expectVersion: version,
        })
      : { covered: false, sampledAll: false };
    if (!outcome.covered) auditScope = 'index-partial';
    indexRecallVerified = outcome.covered && outcome.sampledAll;
  }

  // A single page that reported `done` never had a second ranking to
  // disagree with. Anything longer needs the source to say so.
  const rankingUnverified = pagesRead > 1 && pagesVersioned < pagesRead;
  // Every exclusion checked, not merely sampled. An unsampled exclusion
  // could be the highest-ranked document the user was entitled to.
  const recallVerified =
    prefiltered === prefilterAudits && (options.auditSource ? indexRecallVerified : true);

  return {
    hits,
    // Filling k is complete. Running out of index is complete. Hitting a
    // budget is NOT — and saying so is the difference between "there are
    // three" and "we stopped looking after three".
    //
    // A recall violation also makes the answer incomplete, whatever the
    // stop reason. The audit only samples, so one confirmed violation
    // means the prefilter is dropping documents the user may see, and the
    // ones it dropped unsampled could outrank everything returned.
    complete:
      (stopped === 'filled' || stopped === 'exhausted') &&
      violations.length === 0 &&
      recallVerified &&
      !rankingChanged &&
      !rankingUnverified &&
      auditScope !== 'index-partial',
    stopped,
    scanned,
    authorizations,
    duplicatesSuppressed,
    prefiltered,
    denied,
    violations,
    cursor,
    auditScope,
    rankingChanged,
    rankingUnverified,
    recallVerified,
  };
}

interface AuditContext<D extends Scored> {
  seen: Set<string>;
  until: Cursor;
  pageSize: number;
  authorize: (document: D) => Promise<'allow' | 'deny'>;
  violations: RecallViolation<D>[];
  remaining: () => number;
  /** Candidates the audit may examine before it must stop. */
  scanBudget: number;
  /** The ranking the main scan ran against, if it said. */
  expectVersion: string | number | undefined;
}

interface AuditOutcome {
  /** The audit reached the end of the range the scan covered. */
  covered: boolean;
  /** Every excluded candidate was authorized, not merely every Nth. */
  sampledAll: boolean;
}

/**
 * Sample what the INDEX filtered out, over the range the scan covered.
 *
 * The application-side prefilter is auditable from inside this process;
 * the index-side one is not, because its exclusions never arrive. So the
 * audit needs a second, widened source — and anything it finds that the
 * main scan never saw, and that the authorizer allows, is a document the
 * user was entitled to and did not get.
 */
async function auditIndexExclusions<D extends Scored>(
  options: RetrieveOptions<D>,
  context: AuditContext<D>,
): Promise<AuditOutcome> {
  const every = options.auditEvery ?? 0;
  const MAX_ROUNDS = 1_000;
  const incomplete: AuditOutcome = { covered: false, sampledAll: false };
  let cursor: Cursor | null = null;
  let missed = 0;
  let sampled = 0;
  let examined = 0;
  let pages = 0;
  let versioned = 0;
  let version: string | number | undefined;

  /**
   * Coverage means the widened scan actually REACHED the scan's boundary.
   *
   * An audit source that returns `{ items: [], done: true }` has said
   * nothing about the range, and calling that complete coverage certifies
   * a recall guarantee against a source that was never read.
   */
  const reached = (): boolean => cursor !== null && compare(cursor, context.until) >= 0;

  const finish = (covered: boolean): AuditOutcome => ({
    covered: covered && reached(),
    // A multi-page audit that cannot say which ranking it walked has the
    // same hole the main scan has: an excluded document promoted above the
    // audit cursor between pages is skipped in silence.
    sampledAll:
      covered && reached() && missed === sampled && !(pages > 1 && versioned < pages),
  });

  for (let round = 0; round < MAX_ROUNDS; round++) {
    // Every early exit below is a FAILURE to cover the range, and each one
    // used to return silently — leaving the result claiming the index-side
    // ACL had been verified when the audit never ran.
    if (context.remaining() <= 0 || examined >= context.scanBudget) return incomplete;
    const page: Page<D> = await options.auditSource!.page(cursor, context.pageSize);
    if (!page || !Array.isArray(page.items)) return incomplete;
    if (page.items.length === 0) return page.done === true ? finish(true) : incomplete;

    assertOrdered(page.items, cursor);

    pages++;
    if (page.version !== undefined) {
      versioned++;
      if (version === undefined) version = page.version;
      else if (page.version !== version) return incomplete;
    }
    // The widened source walking a different ranking than the scan cannot
    // be compared against it.
    if (context.expectVersion !== undefined && version !== undefined && version !== context.expectVersion) {
      return incomplete;
    }

    for (const document of page.items) {
      if (cursor && !isAfter(document, cursor)) continue;
      cursor = cursorOf(document);
      // Past where the scan reached. Beyond this, absence is not evidence
      // of exclusion — it is just where the scan stopped.
      if (compare(document, context.until) > 0) return finish(true);
      // The widened source has no ACL filter, so it can hold far more
      // candidates than the main one. A small maxScanned with an unbounded
      // audit is a small query with a large one hidden behind it.
      if (++examined > context.scanBudget) return incomplete;
      if (context.seen.has(document.id)) continue;

      missed++;
      if (missed % every !== 0) continue;
      if (context.remaining() <= 0) return incomplete;
      sampled++;
      if ((await context.authorize(document)) === 'allow') {
        context.violations.push({ document, scanned: missed });
      }
    }
    if (page.done) return finish(true);
  }
  return incomplete;
}
