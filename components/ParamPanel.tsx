"use client";
import type { AlgoParam } from "@/lib/types";

interface Props {
  params: AlgoParam[];
  values: Record<string, number | string>;
  onChange: (key: string, value: number | string) => void;
  disabled?: boolean;
}

export default function ParamPanel({ params, values, onChange, disabled }: Props) {
  return (
    <div className="flex flex-col gap-4">
      {params.map((param) => (
        <div key={param.key} className="flex flex-col gap-1.5">
          <div className="flex justify-between items-center">
            <label className="text-xs font-medium text-neutral-300">
              {param.label}
            </label>
            {param.type === "range" && (
              <span className="text-xs font-mono text-indigo-400">
                {values[param.key] ?? param.default}
              </span>
            )}
          </div>

          {param.type === "range" ? (
            <input
              type="range"
              min={param.min}
              max={param.max}
              step={param.step ?? 1}
              value={Number(values[param.key] ?? param.default)}
              disabled={disabled}
              onChange={(e) => onChange(param.key, Number(e.target.value))}
              className="w-full h-1.5 accent-indigo-500 cursor-pointer disabled:cursor-not-allowed disabled:opacity-50"
            />
          ) : (
            <select
              value={String(values[param.key] ?? param.default)}
              disabled={disabled}
              onChange={(e) => onChange(param.key, e.target.value)}
              className="bg-neutral-800 border border-neutral-600 text-neutral-200 text-xs rounded px-2 py-1.5 focus:outline-none focus:border-indigo-500 disabled:opacity-50"
            >
              {param.options?.map((o) => (
                <option key={String(o.value)} value={String(o.value)}>
                  {o.label}
                </option>
              ))}
            </select>
          )}
        </div>
      ))}
    </div>
  );
}
