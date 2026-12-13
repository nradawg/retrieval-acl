/**
 * retrieval-acl — fill top-k with what the user may see, and say so honestly.
 *
 * Two failures, both silent, both the default:
 *
 *   OFFSET PAGING UNDER A LIVE INDEX. Delete a document ranked above the
 *   window and every later one shifts up, so the next page starts one
 *   short and that document is never returned. Insert one and a document
 *   is returned twice. Neither raises anything; the caller just gets nine
 *   of ten, or the same result twice, and reads it as the index's opinion.
 *
 *   AN INDEX FILTER THAT DRIFTED TOO STRICT. The staleness is asymmetric:
 *   a prefilter more PERMISSIVE than the authorizer is harmless, because
 *   the authorizer denies the extras. More RESTRICTIVE is a recall bug
 *   that nothing can attribute — the document never reaches the
 *   authorizer, so no log anywhere records that it was dropped.
 *
 * So paging is by key rather than by count, and the two checks are given
 * vocabularies that do not overlap: `possible`/`excluded` against
 * `allow`/`deny`, one synchronous and one not. Swapping them is a type
 * error rather than a review comment.
 */

export * from './types.js';
export * from './cursor.js';
export * from './retrieve.js';
export * from './adapt.js';
