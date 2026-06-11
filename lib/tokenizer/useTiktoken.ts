"use client";
import { useEffect, useRef, useState } from "react";

export interface TokenResult {
  id: number;
  text: string;
  bytes: number[];
  colorIndex: number;
}

export interface TiktokenStats {
  tokenCount: number;
  charCount: number;
  byteCount: number;
  uniqueTokens: number;
  ratio: number; // chars per token
}

export interface TiktokenState {
  tokens: TokenResult[];
  stats: TiktokenStats;
  loading: boolean;
  error: string | null;
}

// 10 distinct colors cycling
const N_COLORS = 10;

export function useTiktoken(text: string): TiktokenState {
  const [state, setState] = useState<TiktokenState>({
    tokens: [],
    stats: { tokenCount: 0, charCount: 0, byteCount: 0, uniqueTokens: 0, ratio: 0 },
    loading: true,
    error: null,
  });

  // Encoder ref — load once
  const encRef = useRef<import("@dqbd/tiktoken").Tiktoken | null>(null);
  const loadedRef = useRef(false);

  useEffect(() => {
    let cancelled = false;

    async function load() {
      if (!loadedRef.current) {
        try {
          const { get_encoding } = await import("@dqbd/tiktoken");
          encRef.current = get_encoding("cl100k_base");
          loadedRef.current = true;
        } catch (e) {
          if (!cancelled)
            setState((s) => ({ ...s, loading: false, error: String(e) }));
          return;
        }
      }

      if (!cancelled) encode(text);
    }

    function encode(t: string) {
      const enc = encRef.current;
      if (!enc) return;

      if (!t) {
        setState({
          tokens: [],
          stats: { tokenCount: 0, charCount: 0, byteCount: 0, uniqueTokens: 0, ratio: 0 },
          loading: false,
          error: null,
        });
        return;
      }

      try {
        // encode returns Uint32Array of token IDs
        const ids = enc.encode(t);
        const decoder = new TextDecoder("utf-8", { fatal: false });

        const tokens: TokenResult[] = [];
        const seenIds = new Set<number>();
        let byteCount = 0;

        for (let i = 0; i < ids.length; i++) {
          const id = ids[i];
          // decode_single_token_bytes returns Uint8Array for one token
          const bytes = enc.decode_single_token_bytes(id);
          byteCount += bytes.length;
          seenIds.add(id);
          tokens.push({
            id,
            text: decoder.decode(bytes),
            bytes: Array.from(bytes),
            colorIndex: i % N_COLORS,
          });
        }

        const totalBytes = new TextEncoder().encode(t).length;

        setState({
          tokens,
          stats: {
            tokenCount: ids.length,
            charCount: t.length,
            byteCount: totalBytes,
            uniqueTokens: seenIds.size,
            ratio: ids.length > 0 ? Math.round((t.length / ids.length) * 10) / 10 : 0,
          },
          loading: false,
          error: null,
        });
      } catch (e) {
        setState((s) => ({ ...s, loading: false, error: String(e) }));
      }
    }

    load();
    return () => { cancelled = true; };
  }, [text]);

  return state;
}
