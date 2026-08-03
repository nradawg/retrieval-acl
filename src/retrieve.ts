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

import { assertOrdered, cursorOf, isAfter, type Cursor } from './cursor.js';
import {
  RetrievalError,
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
  /** Ceiling on candidates examined before giving up. */
  maxScanned?: number;
  /** Ceiling on authorizer calls, which are the expensive ones. */
  maxAuthorizations?: number;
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
  const maxAuthorizations = options.maxAuthorizations ?? Number.POSITIVE_INFINITY;
  const auditEvery = options.auditEvery ?? 0;
  positiveInt(maxScanned, 'maxScanned');
  if (auditEvery !== 0) positiveInt(auditEvery, 'auditEvery');

  const hits: D[] = [];
  const violations: RecallViolation<D>[] = [];
  const seen = new Set<string>();
  let cursor: Cursor | null = null;
  let scanned = 0;
  let authorizations = 0;
  let duplicatesSuppressed = 0;
  let prefiltered = 0;
  let denied = 0;
  let excludedCount = 0;
  let stopped: StopReason = 'exhausted';

  if (k === 0) {
    return {
      hits, complete: true, stopped: 'filled', scanned, authorizations,
      duplicatesSuppressed, prefiltered, denied, violations, cursor,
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

  scanning: while (true) {
    const page: Page<D> = await options.source.page(cursor, pageSize);
    if (!page || !Array.isArray(page.items)) {
      throw new RetrievalError('The source returned a page without an items array', 'sourceContract');
    }
    assertOrdered(page.items, cursor);

    for (const document of page.items) {
      // Overlap is not the source misbehaving — a score updated mid-scan
      // can legitimately move a document back across the cursor. It just
      // must not be counted, authorized, or returned twice.
      if (seen.has(document.id) || (cursor && !isAfter(document, cursor))) {
        duplicatesSuppressed++;
        continue;
      }
      seen.add(document.id);
      scanned++;
      cursor = cursorOf(document);

      if (options.prefilter) {
        const visibility = options.prefilter(document);
        if (visibility !== 'possible' && visibility !== 'excluded') {
          throw new RetrievalError(
            `The prefilter returned ${JSON.stringify(visibility)} for ` +
              `${JSON.stringify(document.id)}; only "possible" or "excluded" are answers`,
            'badArgs',
          );
        }
        if (visibility === 'excluded') {
          prefiltered++;
          excludedCount++;
          // The audit. Its whole purpose is to make a broken asymmetry
          // attributable, so it runs before the budget checks below — a
          // violation found is worth more than one authorization saved.
          if (auditEvery > 0 && excludedCount % auditEvery === 0) {
            if ((await authorize(document)) === 'allow') {
              violations.push({ document, scanned });
            }
          }
          if (scanned >= maxScanned) {
            stopped = 'scanLimit';
            break scanning;
          }
          continue;
        }
      }

      if (authorizations >= maxAuthorizations) {
        stopped = 'authorizationLimit';
        break scanning;
      }
      if ((await authorize(document)) === 'allow') {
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
    if (page.items.length === 0) {
      // A source that returns nothing but does not say it is done would
      // spin forever. Treating it as exhausted is the only termination
      // that does not invent results.
      stopped = 'exhausted';
      break;
    }
  }

  return {
    hits,
    // Filling k is complete. Running out of index is complete. Hitting a
    // budget is NOT — and saying so is the difference between "there are
    // three" and "we stopped looking after three".
    complete: stopped === 'filled' || stopped === 'exhausted',
    stopped,
    scanned,
    authorizations,
    duplicatesSuppressed,
    prefiltered,
    denied,
    violations,
    cursor,
  };
}
