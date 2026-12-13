/**
 * Adapters from the shapes retrieval stacks actually return.
 *
 * `retrieve()` wants `{ id, score }` documents and an authorizer. Real hits
 * arrive as LangChain `[Document, score]` tuples, LlamaIndex
 * `NodeWithScore`, or vector store matches with `metadata`/`payload`.
 *
 * Everything here fails closed. A hit with no usable id or score is
 * rejected and reported, never ranked. A document whose access metadata is
 * missing or unreadable is denied, never allowed.
 */

import { compare, isAfter, type Cursor } from './cursor.js';
import type { CandidateSource } from './retrieve.js';
import type { Authorizer, Scored } from './types.js';

/** A hit in the one shape the rest of this module understands. */
export interface AdaptedHit extends Scored {
  /** Access metadata as found. `undefined` when absent or not a plain object. */
  metadata: Record<string, unknown> | undefined;
  text: string | undefined;
  /** The input, untouched, for handing back to the framework it came from. */
  raw: unknown;
}

export interface RejectedHit {
  index: number;
  reason: 'notAnObject' | 'missingId' | 'badScore';
  raw: unknown;
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const firstString = (...values: unknown[]): string | undefined => {
  for (const value of values) {
    if (typeof value === 'string' && value !== '') return value;
    if (typeof value === 'number' && Number.isFinite(value)) return String(value);
  }
  return undefined;
};

/**
 * Normalise one hit, or say why it cannot be ranked.
 *
 * Recognised: `[doc, score]` tuples (LangChain `similaritySearchWithScore`),
 * `{ node, score }` (LlamaIndex), and flat `{ id, score, metadata | payload }`
 * (Pinecone, Qdrant, Chroma style). The id is taken from `id`, `id_`, `_id`,
 * then `metadata.id`. No id is invented: two hits without one cannot be told
 * apart, and the dedupe in `retrieve()` depends on ids being real.
 */
export function adaptHit(input: unknown): AdaptedHit | RejectedHit['reason'] {
  let body: unknown = input;
  let score: unknown;
  if (Array.isArray(input) && input.length === 2) {
    [body, score] = input;
  } else if (isRecord(input)) {
    score = input.score;
    if (isRecord(input.node)) body = input.node;
    else if (isRecord(input.document)) body = input.document;
  }
  if (!isRecord(body)) return 'notAnObject';
  const metadata = isRecord(body.metadata) ? body.metadata : isRecord(body.payload) ? body.payload : undefined;
  if (score === undefined) score = body.score;
  const id = firstString(body.id, body.id_, body._id, metadata?.id);
  if (id === undefined) return 'missingId';
  if (typeof score !== 'number' || !Number.isFinite(score)) return 'badScore';
  const text = firstString(body.pageContent, body.text, body.content);
  return { id, score, metadata, text, raw: input };
}

/** Normalise a batch. Rejected hits are reported, never returned as items. */
export function adaptHits(inputs: readonly unknown[]): { items: AdaptedHit[]; rejected: RejectedHit[] } {
  const items: AdaptedHit[] = [];
  const rejected: RejectedHit[] = [];
  inputs.forEach((raw, index) => {
    const hit = adaptHit(raw);
    if (typeof hit === 'string') rejected.push({ index, reason: hit, raw });
    else items.push(hit);
  });
  return { items, rejected };
}

/**
 * A keyset-paged source over hits already in memory (one over-fetched
 * `similaritySearchWithScore(query, 200)`, a JSONL export).
 *
 * Sorted here, so the input order does not matter. Unrankable hits are
 * left out and listed on `rejected`.
 */
export function sourceFromHits(
  inputs: readonly unknown[],
  version: string | number = 'static',
): CandidateSource<AdaptedHit> & { rejected: RejectedHit[] } {
  const { items, rejected } = adaptHits(inputs);
  const sorted = [...items].sort(compare);
  return {
    rejected,
    async page(after: Cursor | null, limit: number) {
      const rest = after ? sorted.filter((hit) => isAfter(hit, after)) : sorted;
      const page = rest.slice(0, limit);
      return { items: page, done: page.length === rest.length, version };
    },
  };
}

export interface MetadataAuthorizerOptions {
  /** Metadata field listing who may read the document. */
  field: string;
  /** The ids (user, groups, tenants) the caller holds. */
  principals: readonly string[];
}

/**
 * An authorizer that reads an allow-list out of each hit's metadata.
 *
 * Allows only when the field is a non-empty string or an array made up
 * entirely of strings, and one of them is a principal the caller holds.
 * Missing metadata, a missing field, a number, an object, a mixed array,
 * an empty list, or no principals at all: deny. There is no wildcard.
 */
export function metadataAuthorizer<D extends Scored & { metadata?: unknown }>(
  options: MetadataAuthorizerOptions,
): Authorizer<D> {
  if (typeof options?.field !== 'string' || options.field === '') {
    throw new TypeError('metadataAuthorizer needs a non-empty field name');
  }
  if (!Array.isArray(options.principals) || options.principals.some((p) => typeof p !== 'string' || p === '')) {
    throw new TypeError('metadataAuthorizer needs principals as an array of non-empty strings');
  }
  const held = new Set<string>(options.principals);
  const { field } = options;
  return async (document) => {
    try {
      const metadata: unknown = document?.metadata;
      if (!isRecord(metadata) || !Object.prototype.hasOwnProperty.call(metadata, field)) return 'deny';
      const value = metadata[field];
      const listed = typeof value === 'string' ? [value] : value;
      if (!Array.isArray(listed) || listed.length === 0) return 'deny';
      if (!listed.every((entry) => typeof entry === 'string' && entry !== '')) return 'deny';
      return listed.some((entry) => held.has(entry as string)) ? 'allow' : 'deny';
    } catch {
      // A getter or proxy that throws is unreadable metadata.
      return 'deny';
    }
  };
}
