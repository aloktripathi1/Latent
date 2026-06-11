"use client";
import { useEffect, useRef } from "react";

interface Props {
  explanation: string;
  step: number;
  total: number;
}

// Very lightweight markdown-to-HTML: bold only (**text**)
function renderMd(text: string): string {
  return text.replace(/\*\*(.+?)\*\*/g, "<strong class=\"text-white\">$1</strong>");
}

export default function ExplanationPanel({ explanation, step, total }: Props) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (ref.current) {
      ref.current.classList.remove("animate-fadeIn");
      void ref.current.offsetWidth; // force reflow
      ref.current.classList.add("animate-fadeIn");
    }
  }, [step]);

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-widest text-neutral-500">
          Explanation
        </span>
        {total > 0 && (
          <span className="text-xs text-neutral-600 tabular-nums">
            {step + 1} / {total}
          </span>
        )}
      </div>
      <div
        ref={ref}
        className="text-sm text-neutral-300 leading-relaxed animate-fadeIn min-h-[80px]"
        dangerouslySetInnerHTML={{
          __html: explanation
            ? renderMd(explanation)
            : "<span class='text-neutral-600'>Run the algorithm to see step-by-step explanations.</span>",
        }}
      />
    </div>
  );
}
