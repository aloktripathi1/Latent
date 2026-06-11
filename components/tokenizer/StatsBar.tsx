"use client";
import type { TiktokenStats } from "@/lib/tokenizer/useTiktoken";

interface Props {
  stats: TiktokenStats;
  loading: boolean;
}

export default function StatsBar({ stats, loading }: Props) {
  const items = [
    {
      label: "Tokens",
      value: stats.tokenCount.toLocaleString(),
      color: "text-indigo-400",
      title: "Number of BPE tokens in the input",
    },
    {
      label: "Characters",
      value: stats.charCount.toLocaleString(),
      color: "text-amber-400",
      title: "Unicode codepoints in the input",
    },
    {
      label: "Bytes",
      value: stats.byteCount.toLocaleString(),
      color: "text-emerald-400",
      title: "UTF-8 encoded bytes",
    },
    {
      label: "Unique tokens",
      value: stats.uniqueTokens.toLocaleString(),
      color: "text-cyan-400",
      title: "Distinct token IDs used",
    },
    {
      label: "Chars / token",
      value: stats.tokenCount > 0 ? stats.ratio.toFixed(1) : "—",
      color: "text-pink-400",
      title: "Average characters per token. English prose ≈ 4",
    },
  ];

  return (
    <div className="flex items-center gap-0 border-b border-neutral-800 shrink-0 bg-neutral-950/50">
      {items.map((item, i) => (
        <div
          key={item.label}
          title={item.title}
          className={`flex-1 flex flex-col items-center py-2 gap-0.5 cursor-default ${
            i > 0 ? "border-l border-neutral-800" : ""
          }`}
        >
          <span
            className={`text-base font-bold tabular-nums transition-opacity ${
              loading ? "opacity-40" : "opacity-100"
            } ${item.color}`}
          >
            {item.value}
          </span>
          <span className="text-[10px] text-neutral-600 uppercase tracking-wide">
            {item.label}
          </span>
        </div>
      ))}
    </div>
  );
}
