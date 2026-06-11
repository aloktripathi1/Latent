"use client";
import { useState } from "react";
import type { TokenResult } from "@/lib/tokenizer/useTiktoken";
import { TOKEN_COLORS } from "./TokenizerPage";
import { ChevronRight, ChevronDown } from "lucide-react";

interface Props {
  sampleText: string;
  tokens: TokenResult[];
}

const SECTIONS = [
  {
    id: "what",
    title: "What is tokenization?",
    body: `Tokenization converts raw text into a sequence of integers (token IDs) that a language model can process. Instead of working with characters or whole words, modern LLMs use **subword tokens** — fragments that sit between single characters and whole words.

This lets the model handle rare words by splitting them into common parts, while keeping frequent words as single tokens. "unhappiness" might become ["un", "happ", "iness"] depending on the vocabulary.`,
  },
  {
    id: "bpe",
    title: "Byte-Pair Encoding (BPE)",
    body: `BPE starts from individual bytes and repeatedly merges the most frequent adjacent pair into a new token. This is repeated until a target vocabulary size (e.g. 100,000) is reached.

The result is a vocabulary of byte sequences, from single bytes (e.g. 'a' = 64) up to common words and phrases (e.g. ' the' = 279, ' import' = 1330).`,
  },
  {
    id: "pretok",
    title: "Pre-tokenization (the regex split)",
    body: `Before BPE runs, text is split into "pre-tokens" using a regex. cl100k_base uses a pattern that separates:
• Words (with optional leading space)
• Numbers (up to 3 digits per chunk)
• Punctuation and symbols
• Whitespace runs

This prevents BPE from merging across word boundaries — " dog" and "dog" are separate entries in the vocabulary.`,
  },
  {
    id: "vocab",
    title: "The cl100k_base vocabulary",
    body: `GPT-4 and Claude models use vocabularies derived from cl100k_base — 100,277 tokens trained on a diverse multilingual corpus.

Key properties:
• Common English words → 1 token: "the" (279), "hello" (15339)
• Spaces matter: " the" ≠ "the"
• Numbers are often split: "2024" → ["202", "4"]
• Unicode: emoji and CJK characters tend to use more tokens
• Code has many single-token keywords: "function", "return", "import"`,
  },
  {
    id: "tips",
    title: "Practical implications",
    body: `Understanding tokenization helps you write better prompts:

• **Token efficiency**: "don't" (1 token) is cheaper than "do not" (2 tokens)
• **Arithmetic**: models struggle because numbers are split unpredictably
• **Languages**: English is cheapest; CJK ~3× more tokens per character
• **Code**: trailing spaces and indentation count — they're separate tokens
• **Counting**: asking a model to "count characters" is hard since it sees tokens, not chars`,
  },
];

export default function HowItWorks({ sampleText, tokens }: Props) {
  const [open, setOpen] = useState<string[]>(["what", "bpe"]);

  function toggle(id: string) {
    setOpen((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  }

  return (
    <div className="flex flex-col gap-0 divide-y divide-neutral-800/60">
      {/* BPE steps walkthrough with the actual input */}
      <BPEWalkthrough text={sampleText} tokens={tokens} />

      {/* Accordion sections */}
      {SECTIONS.map((sec) => {
        const isOpen = open.includes(sec.id);
        return (
          <div key={sec.id}>
            <button
              onClick={() => toggle(sec.id)}
              className="w-full flex items-center justify-between px-4 py-3 text-left hover:bg-neutral-900/50 transition-colors"
            >
              <span className="text-sm font-medium text-neutral-200">{sec.title}</span>
              {isOpen ? (
                <ChevronDown size={14} className="text-neutral-500 shrink-0" />
              ) : (
                <ChevronRight size={14} className="text-neutral-500 shrink-0" />
              )}
            </button>
            {isOpen && (
              <div className="px-4 pb-4">
                <RichText text={sec.body} />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

// ─── BPE Walkthrough ────────────────────────────────────────────────────────

function BPEWalkthrough({ text, tokens }: { text: string; tokens: TokenResult[] }) {
  const words = text.split(/\s+/).filter(Boolean).slice(0, 6);

  return (
    <div className="px-4 py-4 bg-neutral-950/40">
      <p className="text-xs font-semibold uppercase tracking-widest text-neutral-500 mb-3">
        BPE pipeline for your input
      </p>

      <div className="flex flex-col gap-3 text-xs font-mono">
        {/* Step 1 */}
        <Step n={1} label="Raw text (UTF-8 bytes)">
          <div className="flex flex-wrap gap-1">
            {words.map((w, i) => (
              <span key={i} className="px-1.5 py-0.5 rounded bg-neutral-800 text-neutral-400">
                {JSON.stringify(w)}
              </span>
            ))}
            {text.split(/\s+/).filter(Boolean).length > 6 && (
              <span className="text-neutral-600">…</span>
            )}
          </div>
        </Step>

        {/* Step 2 */}
        <Step n={2} label="Pre-tokenize (regex split on spaces, punctuation, numbers)">
          <div className="flex flex-wrap gap-0.5">
            {words.flatMap((w, wi) => {
              const parts = w.match(/\p{L}+|\p{N}+|[^\p{L}\p{N}]+/gu) ?? [w];
              return parts.map((p, pi) => (
                <span
                  key={`${wi}-${pi}`}
                  className="px-1 py-0.5 rounded border border-neutral-700 text-neutral-300"
                >
                  {p === " " ? "·" : p}
                </span>
              ));
            })}
          </div>
        </Step>

        {/* Step 3 */}
        <Step n={3} label="BPE merges → token IDs from vocab">
          <div className="flex flex-wrap gap-0.5">
            {tokens.slice(0, 20).map((tok, i) => (
              <span
                key={i}
                className="px-1 py-0.5 rounded text-[11px]"
                style={{
                  background: TOKEN_COLORS[tok.colorIndex] + "22",
                  color: TOKEN_COLORS[tok.colorIndex],
                  border: `1px solid ${TOKEN_COLORS[tok.colorIndex]}44`,
                }}
              >
                {tok.id}
              </span>
            ))}
            {tokens.length > 20 && (
              <span className="text-neutral-600 text-[11px] self-center">
                +{tokens.length - 20} more
              </span>
            )}
          </div>
        </Step>

        {/* Step 4 */}
        <Step n={4} label="Model sees a vector for each token ID (embedding lookup)">
          <div className="flex flex-wrap gap-1 items-center">
            {tokens.slice(0, 5).map((tok, i) => (
              <span key={i} className="flex flex-col items-center gap-0.5">
                <span className="text-[10px] text-neutral-500">{tok.id}</span>
                <span
                  className="text-[10px] px-1 py-0.5 rounded"
                  style={{ background: TOKEN_COLORS[tok.colorIndex] + "22", color: TOKEN_COLORS[tok.colorIndex] }}
                >
                  [0.12,·0.87,·…]
                </span>
              </span>
            ))}
            {tokens.length > 0 && (
              <span className="text-neutral-600">→ attention layers →</span>
            )}
          </div>
        </Step>
      </div>
    </div>
  );
}

function Step({ n, label, children }: { n: number; label: string; children: React.ReactNode }) {
  return (
    <div className="flex gap-3">
      <div className="flex flex-col items-center gap-1 shrink-0">
        <div className="w-5 h-5 rounded-full bg-indigo-600/30 border border-indigo-500/50 flex items-center justify-center text-[10px] text-indigo-300 font-bold shrink-0">
          {n}
        </div>
        <div className="w-px flex-1 bg-neutral-800 min-h-2" />
      </div>
      <div className="flex-1 pb-2">
        <p className="text-[11px] text-neutral-500 mb-1.5">{label}</p>
        {children}
      </div>
    </div>
  );
}

// ─── Markdown-lite renderer ─────────────────────────────────────────────────

function RichText({ text }: { text: string }) {
  const lines = text.split("\n");
  return (
    <div className="flex flex-col gap-1.5">
      {lines.map((line, i) => {
        if (!line.trim()) return <div key={i} className="h-1" />;
        const html = line
          .replace(/\*\*(.+?)\*\*/g, "<strong class='text-white'>$1</strong>")
          .replace(/`(.+?)`/g, "<code class='bg-neutral-800 px-1 rounded text-indigo-300 text-[11px]'>$1</code>");
        const isBullet = line.startsWith("•");
        return (
          <p
            key={i}
            className={`text-xs text-neutral-400 leading-relaxed ${isBullet ? "pl-2" : ""}`}
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      })}
    </div>
  );
}
