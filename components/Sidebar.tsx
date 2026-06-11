"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import REGISTRY from "@/algorithms/registry";
import { Cpu } from "lucide-react";

// Group algorithms by category
function groupBy<T>(arr: T[], key: (t: T) => string): Record<string, T[]> {
  return arr.reduce(
    (acc, item) => {
      const k = key(item);
      (acc[k] = acc[k] ?? []).push(item);
      return acc;
    },
    {} as Record<string, T[]>
  );
}

export default function Sidebar() {
  const params = useParams();
  const activeId = params?.id as string | undefined;

  const groups = groupBy(REGISTRY, (a) => a.meta.category);

  return (
    <aside className="w-56 shrink-0 flex flex-col border-r border-neutral-800 h-full">
      {/* Logo */}
      <div className="flex items-center gap-2.5 px-4 py-4 border-b border-neutral-800">
        <div className="w-7 h-7 rounded-lg bg-indigo-600 flex items-center justify-center">
          <Cpu size={14} className="text-white" />
        </div>
        <span className="text-sm font-bold tracking-tight text-white">Latent</span>
      </div>

      {/* Nav */}
      <nav className="flex-1 overflow-y-auto py-3 px-2">
        {Object.entries(groups).map(([category, algos]) => (
          <div key={category} className="mb-4">
            <p className="text-[10px] font-semibold uppercase tracking-widest text-neutral-600 px-2 mb-1">
              {category}
            </p>
            {algos.map((algo) => {
              const isActive = algo.meta.id === activeId;
              return (
                <Link
                  key={algo.meta.id}
                  href={`/algo/${algo.meta.id}`}
                  className={`flex items-center gap-2 px-2 py-1.5 rounded text-sm transition-colors ${
                    isActive
                      ? "bg-indigo-600/20 text-indigo-300 font-medium"
                      : "text-neutral-400 hover:text-white hover:bg-neutral-800"
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                      isActive ? "bg-indigo-400" : "bg-neutral-700"
                    }`}
                  />
                  {algo.meta.name}
                </Link>
              );
            })}
          </div>
        ))}
      </nav>

      {/* Footer */}
      <div className="px-4 py-3 border-t border-neutral-800">
        <p className="text-[10px] text-neutral-700">
          Click canvas to add points
        </p>
      </div>
    </aside>
  );
}
