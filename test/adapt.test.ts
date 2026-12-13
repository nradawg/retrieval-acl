import { describe, expect, it } from 'vitest';
import { adaptHit, adaptHits, metadataAuthorizer, retrieve, sourceFromHits } from '../src/index.js';

describe('adaptHit', () => {
  it('reads a LangChain [Document, score] tuple', () => {
    const hit = adaptHit([{ id: 'a', pageContent: 'hello', metadata: { allowed: ['eng'] } }, 0.9]);
    expect(hit).toMatchObject({ id: 'a', score: 0.9, text: 'hello', metadata: { allowed: ['eng'] } });
  });

  it('reads a LlamaIndex NodeWithScore', () => {
    const hit = adaptHit({ node: { id_: 'n1', text: 'body', metadata: { allowed: 'u1' } }, score: 0.5 });
    expect(hit).toMatchObject({ id: 'n1', score: 0.5, text: 'body', metadata: { allowed: 'u1' } });
  });

  it('reads a flat vector store match with payload, and falls back to metadata.id', () => {
    expect(adaptHit({ id: 7, score: 0.3, payload: { allowed: ['x'] } })).toMatchObject({ id: '7', metadata: { allowed: ['x'] } });
    expect(adaptHit([{ pageContent: 't', metadata: { id: 'm1' } }, 0.2])).toMatchObject({ id: 'm1' });
  });

  it('keeps the raw input and leaves unreadable metadata undefined', () => {
    const raw = { id: 'a', score: 1, metadata: 'oops' };
    const hit = adaptHit(raw);
    expect(hit).toMatchObject({ id: 'a', metadata: undefined });
    expect((hit as { raw: unknown }).raw).toBe(raw);
  });

  it('rejects what it cannot rank instead of inventing an id or score', () => {
    expect(adaptHit(null)).toBe('notAnObject');
    expect(adaptHit('text')).toBe('notAnObject');
    expect(adaptHit({ score: 0.4, metadata: {} })).toBe('missingId');
    expect(adaptHit({ id: '', score: 0.4 })).toBe('missingId');
    expect(adaptHit({ id: 'a' })).toBe('badScore');
    expect(adaptHit({ id: 'a', score: NaN })).toBe('badScore');
    expect(adaptHit([{ id: 'a' }, '0.9'])).toBe('badScore');
  });

  it('reports rejected hits with their index', () => {
    const { items, rejected } = adaptHits([{ id: 'a', score: 1 }, { score: 1 }, 42]);
    expect(items.map((hit) => hit.id)).toEqual(['a']);
    expect(rejected.map(({ index, reason }) => [index, reason])).toEqual([[1, 'missingId'], [2, 'notAnObject']]);
  });
});

describe('metadataAuthorizer fails closed', () => {
  const authorize = metadataAuthorizer({ field: 'allowed', principals: ['eng', 'u1'] });
  const verdict = (metadata: unknown) => authorize({ id: 'x', score: 1, metadata });

  it('allows only a listed principal', async () => {
    expect(await verdict({ allowed: ['sales', 'eng'] })).toBe('allow');
    expect(await verdict({ allowed: 'u1' })).toBe('allow');
    expect(await verdict({ allowed: ['sales'] })).toBe('deny');
  });

  it('denies missing or unreadable access metadata', async () => {
    for (const metadata of [
      undefined, null, 'eng', ['eng'], {}, { allowed: undefined }, { allowed: null }, { allowed: [] },
      { allowed: '' }, { allowed: true }, { allowed: 1 }, { allowed: { eng: true } }, { allowed: ['eng', 3] },
      { allowed: ['eng', ''] }, { allowed: '*' }, { other: ['eng'] },
    ]) {
      expect(await verdict(metadata), JSON.stringify(metadata)).toBe('deny');
    }
  });

  it('denies an inherited field and a getter that throws', async () => {
    expect(await verdict(Object.create({ allowed: ['eng'] }))).toBe('deny');
    const throwing = { get allowed(): string[] { throw new Error('boom'); } };
    expect(await verdict(throwing)).toBe('deny');
  });

  it('denies everything when the caller holds no principals', async () => {
    const none = metadataAuthorizer({ field: 'allowed', principals: [] });
    expect(await none({ id: 'x', score: 1, metadata: { allowed: ['eng'] } })).toBe('deny');
  });

  it('rejects bad options up front', () => {
    expect(() => metadataAuthorizer({ field: '', principals: ['a'] })).toThrow(TypeError);
    expect(() => metadataAuthorizer({ field: 'allowed', principals: ['a', ''] })).toThrow(TypeError);
    expect(() => metadataAuthorizer({ field: 'allowed', principals: 'eng' as unknown as string[] })).toThrow(TypeError);
  });
});

describe('sourceFromHits with retrieve', () => {
  it('fills k from mixed framework shapes and never returns an unreadable one', async () => {
    const source = sourceFromHits([
      [{ id: 'lc-open', pageContent: 'a', metadata: { allowed: ['eng'] } }, 0.5],
      { node: { id_: 'li-secret', text: 'b', metadata: { allowed: ['legal'] } }, score: 0.99 },
      { id: 'vs-nometa', score: 0.98 },
      { id: 'vs-open', score: 0.7, payload: { allowed: 'eng' } },
      { score: 1, metadata: { allowed: ['eng'] } },
      { id: 'vs-badacl', score: 0.97, metadata: { allowed: 42 } },
    ]);
    const result = await retrieve({
      k: 2,
      source,
      authorize: metadataAuthorizer({ field: 'allowed', principals: ['eng'] }),
      pageSize: 2,
    });
    expect(result.hits.map((hit) => hit.id)).toEqual(['vs-open', 'lc-open']);
    expect(result.complete).toBe(true);
    expect(source.rejected.map((r) => r.reason)).toEqual(['missingId']);
  });
});
