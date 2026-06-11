/**
 * Minimal BPE tokenizer compatible with cl100k_base (GPT-4 / tiktoken).
 * Runs entirely client-side — no API calls.
 *
 * Approach:
 *  1. Split input with the cl100k regex (same as tiktoken's pretokenizer).
 *  2. Encode each pre-token as UTF-8 bytes.
 *  3. Apply BPE merges greedily until no merge can be applied.
 *  4. Map resulting byte sequences to token IDs via the vocab map.
 *
 * The vocab and merges are loaded lazily from /tokenizer/ (public folder).
 */

// ─── Regex (cl100k_base pretokenizer) ─────────────────────────────────────
// Simplified but faithful version of the official pattern.
const CL100K_PATTERN =
  /(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

// ─── Types ─────────────────────────────────────────────────────────────────

export interface Token {
  id: number;
  text: string;       // decoded text (may contain replacement char for non-UTF8)
  bytes: Uint8Array;
  colorIndex: number; // 0-based index for coloring in the UI
}

export interface TokenizerResult {
  tokens: Token[];
  tokenCount: number;
  charCount: number;
  byteCount: number;
  uniqueTokens: number;
}

// ─── Vocab loader ──────────────────────────────────────────────────────────

let vocabCache: Map<string, number> | null = null;
let mergesCache: [string, string][] | null = null;

/** Byte-level base vocab: each single byte maps to a string key */
function byteToStr(b: number): string {
  return String.fromCharCode(b);
}

// ─── Core BPE ─────────────────────────────────────────────────────────────

function getStats(ids: string[]): Map<string, number> {
  const stats = new Map<string, number>();
  for (let i = 0; i < ids.length - 1; i++) {
    const pair = ids[i] + "\x00" + ids[i + 1];
    stats.set(pair, (stats.get(pair) ?? 0) + 1);
  }
  return stats;
}

function mergeIds(ids: string[], pair: [string, string], newId: string): string[] {
  const out: string[] = [];
  let i = 0;
  while (i < ids.length) {
    if (i < ids.length - 1 && ids[i] === pair[0] && ids[i + 1] === pair[1]) {
      out.push(newId);
      i += 2;
    } else {
      out.push(ids[i]);
      i++;
    }
  }
  return out;
}

/**
 * Encode a single pre-token (already split by the pretokenizer regex).
 * Returns an array of token byte-strings.
 */
function encodePretokenBPE(
  pretoken: string,
  mergeRank: Map<string, number>,
): string[] {
  // Start as individual bytes
  const encoder = new TextEncoder();
  const bytes = encoder.encode(pretoken);
  let ids: string[] = Array.from(bytes).map(byteToStr);

  if (ids.length === 1) return ids;

  // Iteratively apply lowest-rank merge
  // eslint-disable-next-line no-constant-condition
  while (true) {
    let bestRank = Infinity;
    let bestPair: [string, string] | null = null;

    for (let i = 0; i < ids.length - 1; i++) {
      const key = ids[i] + "\x00" + ids[i + 1];
      const rank = mergeRank.get(key);
      if (rank !== undefined && rank < bestRank) {
        bestRank = rank;
        bestPair = [ids[i], ids[i + 1]];
      }
    }

    if (!bestPair) break;

    const merged = bestPair[0] + bestPair[1];
    ids = mergeIds(ids, bestPair, merged);
  }

  return ids;
}

// ─── Public API ────────────────────────────────────────────────────────────

/**
 * Tokenize text using a provided vocab and merges list.
 * vocab: Map<byteStr, tokenId>
 * merges: ordered list of [a, b] pairs (BPE merges in priority order)
 */
export function tokenize(
  text: string,
  vocab: Map<string, number>,
  merges: [string, string][],
): TokenizerResult {
  if (!text) {
    return { tokens: [], tokenCount: 0, charCount: 0, byteCount: 0, uniqueTokens: 0 };
  }

  // Build merge rank map for O(1) lookup
  const mergeRank = new Map<string, number>();
  for (let i = 0; i < merges.length; i++) {
    mergeRank.set(merges[i][0] + "\x00" + merges[i][1], i);
  }

  // Pre-tokenize
  const pretokens = text.match(CL100K_PATTERN) ?? [text];

  const encoder = new TextEncoder();
  const decoder = new TextDecoder("utf-8", { fatal: false });

  const tokens: Token[] = [];
  let colorIdx = 0;
  const seenIds = new Set<number>();

  for (const pretoken of pretokens) {
    const byteStrs = encodePretokenBPE(pretoken, mergeRank);

    for (const bs of byteStrs) {
      // Convert byte-string back to Uint8Array
      const bytes = new Uint8Array(bs.length);
      for (let i = 0; i < bs.length; i++) bytes[i] = bs.charCodeAt(i);

      const id = vocab.get(bs) ?? 0;
      seenIds.add(id);

      tokens.push({
        id,
        text: decoder.decode(bytes),
        bytes,
        colorIndex: colorIdx % 10,
      });
      colorIdx++;
    }
  }

  const totalBytes = encoder.encode(text).length;

  return {
    tokens,
    tokenCount: tokens.length,
    charCount: text.length,
    byteCount: totalBytes,
    uniqueTokens: seenIds.size,
  };
}
