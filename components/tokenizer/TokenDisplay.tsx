"use client";
import type { TokenResult } from "@/lib/tokenizer/useTiktoken";
import { TOKEN_COLORS, repr } from "./TokenizerPage";

interface Props {
  tokens: TokenResult[];
  text: string;
  loading: boolean;
  error: string | null;
  hoveredId: number | null;
  onHover: (i: number | null) => void;
}

export default function TokenDisplay({ tokens, text, loading, error, hoveredId, onHover }: Props) {
  if (error) {
    return (
      <div className="p-4 text-xs text-red-400 font-mono">
        Error: {error}
      </div>
    );
  }

  if (!text) {
    return (
      <div className="flex items-center justify-center h-full text-neutral-600 text-xs">
        Start typing to see token blocks
      </div>
    );
  }

  if (loading && tokens.length === 0) {
    return (
      <div className="flex items-center justify-center h-full text-neutral-600 text-xs animate-pulse">
        Loading tokenizer…
      </div>
    );
  }

  return (
    <div className="p-4">
      {/* Token block view */}
      <div className="flex flex-wrap gap-0.5 leading-loose">
        {tokens.map((tok, i) => {
          const color = TOKEN_COLORS[tok.colorIndex];
          const isHovered = hoveredId === i;
          return (
            <span
              key={i}
              onMouseEnter={() => onHover(i)}
              onMouseLeave={() => onHover(null)}
              className="relative inline-flex flex-col items-center cursor-default select-none"
            >
              {/* Token ID pill shown on hover */}
              {isHovered && (
                <span
                  className="absolute -top-5 left-1/2 -translate-x-1/2 text-[10px] font-mono px-1 rounded whitespace-nowrap z-10 pointer-events-none"
                  style={{ background: color + "33", color }}
                >
                  {tok.id}
                </span>
              )}
              <span
                className="px-0.5 py-0.5 text-sm font-mono rounded transition-all"
                style={{
                  background: isHovered ? color + "55" : color + "22",
                  color: isHovered ? "#fff" : color,
                  borderBottom: `2px solid ${color}`,
                  outline: isHovered ? `1px solid ${color}` : "none",
                }}
              >
                {repr(tok.text) || <ByteFallback bytes={tok.bytes} color={color} />}
              </span>
            </span>
          );
        })}
      </div>

      {/* Hover detail card */}
      {hoveredId !== null && tokens[hoveredId] && (
        <TokenDetail token={tokens[hoveredId]} index={hoveredId} />
      )}
    </div>
  );
}

function TokenDetail({ token, index }: { token: TokenResult; index: number }) {
  const color = TOKEN_COLORS[token.colorIndex];
  return (
    <div
      className="mt-4 rounded-lg p-3 border text-xs font-mono"
      style={{ borderColor: color + "44", background: color + "11" }}
    >
      <div className="flex items-center gap-2 mb-2">
        <span className="font-semibold text-white" style={{ color }}>
          Token #{index + 1}
        </span>
        <span className="text-neutral-500">·</span>
        <span className="text-neutral-400">ID {token.id}</span>
      </div>
      <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-neutral-400">
        <span className="text-neutral-600">Text</span>
        <span className="text-white">{JSON.stringify(token.text)}</span>
        <span className="text-neutral-600">Bytes</span>
        <span className="text-white">{token.bytes.length} byte{token.bytes.length !== 1 ? "s" : ""}</span>
        <span className="text-neutral-600">Hex</span>
        <span className="text-white">
          {token.bytes.map((b) => b.toString(16).padStart(2, "0")).join(" ")}
        </span>
        <span className="text-neutral-600">Decimal</span>
        <span className="text-white">{token.bytes.join(", ")}</span>
      </div>
    </div>
  );
}

function ByteFallback({ bytes, color }: { bytes: number[]; color: string }) {
  return (
    <span style={{ color }} className="text-[10px]">
      {bytes.map((b) => b.toString(16).padStart(2, "0")).join("")}
    </span>
  );
}
