"use client";
import { useState, useCallback, useRef } from "react";
import { useTiktoken } from "@/lib/tokenizer/useTiktoken";
import TokenDisplay from "./TokenDisplay";
import StatsBar from "./StatsBar";
import HowItWorks from "./HowItWorks";
import { RotateCcw, Sparkles } from "lucide-react";

const SAMPLES = [
  {
    label: "English prose",
    text: "The quick brown fox jumps over the lazy dog. Tokenization splits text into subword units.",
  },
  {
    label: "Code",
    text: `function fibonacci(n) {\n  if (n <= 1) return n;\n  return fibonacci(n - 1) + fibonacci(n - 2);\n}`,
  },
  {
    label: "Numbers",
    text: "The year 2024 saw 1,234,567 visitors. Pi is approximately 3.14159265358979.",
  },
  {
    label: "Mixed languages",
    text: "Hello! こんにちは 你好 Bonjour مرحبا — tokenizers handle Unicode differently.",
  },
  {
    label: "Whitespace",
    text: "Leading    spaces and\ttabs\nare    tokenized    separately    from    words.",
  },
];

export default function TokenizerPage() {
  const [text, setText] = useState(SAMPLES[0].text);
  const [activeTab, setActiveTab] = useState<"tokens" | "howItWorks">("tokens");
  const [hoveredId, setHoveredId] = useState<number | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const { tokens, stats, loading, error } = useTiktoken(text);

  const handleSample = useCallback((t: string) => {
    setText(t);
    textareaRef.current?.focus();
  }, []);

  return (
    <div className="flex flex-col h-full overflow-hidden">
      {/* Header */}
      <div className="flex items-center justify-between px-5 py-3 border-b border-neutral-800 shrink-0">
        <div>
          <h2 className="text-sm font-semibold text-white">Tokenization</h2>
          <p className="text-xs text-neutral-500 mt-0.5">
            BPE · cl100k_base · GPT-4 / Claude compatible
          </p>
        </div>
        <div className="flex gap-1.5">
          {SAMPLES.map((s) => (
            <button
              key={s.label}
              onClick={() => handleSample(s.text)}
              className={`text-xs px-2 py-1 rounded border transition-colors ${
                text === s.text
                  ? "border-indigo-500 bg-indigo-600/20 text-indigo-300"
                  : "border-neutral-700 text-neutral-400 hover:border-neutral-500 hover:text-white"
              }`}
            >
              {s.label}
            </button>
          ))}
          <button
            onClick={() => setText("")}
            title="Clear"
            className="flex items-center gap-1 text-xs px-2 py-1 rounded border border-neutral-700 text-neutral-400 hover:border-neutral-500 hover:text-white transition-colors"
          >
            <RotateCcw size={11} />
          </button>
        </div>
      </div>

      {/* Body */}
      <div className="flex flex-1 min-h-0">
        {/* Left column: input + tokens */}
        <div className="flex-1 flex flex-col min-w-0 border-r border-neutral-800">
          {/* Textarea */}
          <div className="relative border-b border-neutral-800">
            <textarea
              ref={textareaRef}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Type or paste any text…"
              className="w-full h-36 px-4 py-3 bg-transparent text-sm text-neutral-200 placeholder:text-neutral-600 resize-none focus:outline-none font-mono leading-relaxed"
              spellCheck={false}
            />
            {loading && (
              <div className="absolute top-2 right-3 text-xs text-neutral-600 animate-pulse">
                tokenizing…
              </div>
            )}
          </div>

          {/* Stats bar */}
          <StatsBar stats={stats} loading={loading} />

          {/* Tab switcher */}
          <div className="flex border-b border-neutral-800 shrink-0">
            {(["tokens", "howItWorks"] as const).map((tab) => (
              <button
                key={tab}
                onClick={() => setActiveTab(tab)}
                className={`px-4 py-2 text-xs font-medium transition-colors border-b-2 -mb-px ${
                  activeTab === tab
                    ? "border-indigo-500 text-white"
                    : "border-transparent text-neutral-500 hover:text-neutral-300"
                }`}
              >
                {tab === "tokens" ? "Token Blocks" : "How It Works"}
              </button>
            ))}
          </div>

          {/* Tab content */}
          <div className="flex-1 overflow-y-auto">
            {activeTab === "tokens" ? (
              <TokenDisplay
                tokens={tokens}
                text={text}
                loading={loading}
                error={error}
                hoveredId={hoveredId}
                onHover={setHoveredId}
              />
            ) : (
              <HowItWorks sampleText={text.slice(0, 60) || "Hello, world!"} tokens={tokens} />
            )}
          </div>
        </div>

        {/* Right column: token list / details */}
        <div className="w-72 shrink-0 flex flex-col overflow-hidden">
          <div className="px-4 py-2.5 border-b border-neutral-800">
            <span className="text-xs font-semibold uppercase tracking-widest text-neutral-500">
              Token List
            </span>
          </div>
          <div className="flex-1 overflow-y-auto">
            {tokens.length === 0 && !loading && (
              <div className="flex flex-col items-center justify-center h-32 gap-2 text-neutral-600">
                <Sparkles size={18} />
                <p className="text-xs">Type something to see tokens</p>
              </div>
            )}
            <div className="py-1">
              {tokens.map((tok, i) => (
                <div
                  key={i}
                  onMouseEnter={() => setHoveredId(i)}
                  onMouseLeave={() => setHoveredId(null)}
                  className={`flex items-center gap-3 px-4 py-1.5 transition-colors cursor-default ${
                    hoveredId === i ? "bg-neutral-800" : "hover:bg-neutral-900"
                  }`}
                >
                  {/* Color swatch */}
                  <div
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{ background: TOKEN_COLORS[tok.colorIndex] }}
                  />
                  {/* Text repr */}
                  <span className="text-xs font-mono text-neutral-200 flex-1 truncate min-w-0">
                    {repr(tok.text)}
                  </span>
                  {/* ID */}
                  <span className="text-xs font-mono text-neutral-600 tabular-nums shrink-0">
                    {tok.id}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// ─── Helpers ───────────────────────────────────────────────────────────────

export const TOKEN_COLORS = [
  "#6366f1", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6",
  "#06b6d4", "#f97316", "#84cc16", "#ec4899", "#14b8a6",
];

export function repr(s: string): string {
  return s
    .replace(/\n/g, "↵")
    .replace(/\r/g, "↵")
    .replace(/\t/g, "→")
    .replace(/ /g, "·");
}
