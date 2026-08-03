/**
 * The two ACL checks, and why they must not be interchangeable.
 *
 * Permission-aware retrieval has a filter in two places. The INDEX has one,
 * because filtering a million vectors in the application is not a plan; it
 * is built from an ACL snapshot and it is always a little stale. And the
 * application has the authoritative one, which is slow and correct.
 *
 * The staleness is not symmetric, and this is the whole design:
 *
 *   The index filter being MORE PERMISSIVE than the authorizer is
 *   harmless. Extra candidates arrive, the authorizer denies them, and
 *   nothing leaks. It costs a few authorization calls.
 *
 *   The index filter being MORE RESTRICTIVE is a silent recall bug. A
 *   document the user is entitled to see never enters the candidate set,
 *   so the authorizer never sees it, so nothing anywhere records that it
 *   was dropped. The answer is quietly worse and no log says why.
 *
 * Which means the index-side filter may only ever WIDEN, and the two
 * checks must not be swappable by accident. So they do not share a
 * vocabulary: a prefilter says `possible`/`excluded`, an authorizer says
 * `allow`/`deny` and returns a promise. Neither type satisfies the other,
 * so the compiler rejects the swap rather than a reviewer catching it.
 */

export class RetrievalError extends Error {
  constructor(
    message: string,
    readonly code:
      | 'badArgs'
      | 'sourceContract'
      | 'authorizerFailed'
      | 'cursorMismatch',
  ) {
    super(message);
    this.name = 'RetrievalError';
  }
}

/** Anything the source can rank. */
export interface Scored {
  /** Stable across pages. Two documents with the same id are one document. */
  id: string;
  /** Higher is better. Must be finite. */
  score: number;
}

/**
 * The index-side check. May over-include; may NEVER under-include.
 *
 * `excluded` is a promise that no authorizer would have allowed it. Getting
 * that wrong costs recall that nothing measures, which is why
 * {@link RetrieveOptions.auditEvery} exists.
 */
export type Prefilter<D extends Scored> = (document: D) => 'possible' | 'excluded';

/** The authoritative check. Its answer is final. */
export type Authorizer<D extends Scored> = (document: D) => Promise<'allow' | 'deny'>;

/** A document the prefilter excluded that the authorizer would have allowed. */
export interface RecallViolation<D extends Scored> {
  document: D;
  /** Where in the scan it was found, for correlating with source logs. */
  scanned: number;
}

/** Why the fill loop stopped. */
export type StopReason =
  | 'filled'
  | 'exhausted'
  | 'scanLimit'
  | 'authorizationLimit'
  /** The source kept saying more results existed and kept returning none. */
  | 'stalled';

/**
 * How far the recall audit could actually see.
 *
 * `prefilter` is the weaker claim and the easy one to overstate: the
 * application-side callback is audited, but a document the SEARCH BACKEND
 * excluded never reached this process at all, so no callback here can
 * sample it. Verifying that half needs a source that can page without the
 * index-side ACL applied.
 */
export type AuditScope =
  | 'none'
  | 'prefilter'
  /** The widened source was read across the whole range the scan covered. */
  | 'index'
  /**
   * Index auditing was asked for and did not finish.
   *
   * The budget ran out, the widened source stalled, or the range was
   * longer than the audit was allowed to walk. Reporting this as `index`
   * would say the index-side ACL was verified when it was not — and a
   * stale restrictive ACL suppresses authorized documents without ever
   * producing a violation.
   */
  | 'index-partial';
