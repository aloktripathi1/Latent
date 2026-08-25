"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { AlgoModule, AlgoSnapshot } from "@/lib/types";
import { usePlayer } from "@/lib/usePlayer";
import VizCanvas from "./VizCanvas";
import Player from "./Player";
import ParamPanel from "./ParamPanel";
import ExplanationPanel from "./ExplanationPanel";
import { RefreshCw, MousePointerClick, Info } from "lucide-react";

interface Props {
  algo: AlgoModule;
}

export default function AlgoViewer({ algo }: Props) {
  const { meta } = algo;

  // ── Params ────────────────────────────────────────────────────────────────
  const defaultParams = useMemo(
    () =>
      Object.fromEntries(meta.params.map((p) => [p.key, p.default])) as Record<
        string,
        number | string
      >,
    [meta.params]
  );
  const [params, setParams] = useState(defaultParams);

  // ── Canvas data (user-editable points + algo state) ───────────────────────
  const [canvasData, setCanvasData] = useState(() => algo.initState(defaultParams));
  const [snapshots, setSnapshots] = useState<AlgoSnapshot[]>([]);
  const [hasRun, setHasRun] = useState(false);

  // ── Canvas size ───────────────────────────────────────────────────────────
  const containerRef = useRef<HTMLDivElement>(null);
  const [canvasSize, setCanvasSize] = useState({ width: 600, height: 500 });

  useEffect(() => {
    const obs = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry) {
        const { width, height } = entry.contentRect;
        setCanvasSize({ width: Math.floor(width), height: Math.floor(height) });
      }
    });
    if (containerRef.current) obs.observe(containerRef.current);
    return () => obs.disconnect();
  }, []);

  // ── Player ────────────────────────────────────────────────────────────────
  const player = usePlayer(snapshots);
  const currentSnapshot = snapshots[player.currentStep];

  // ── Run algorithm ─────────────────────────────────────────────────────────
  const run = useCallback(() => {
    player.reset();
    const gen = algo.stepGenerator(canvasData, params);
    const snaps: AlgoSnapshot[] = [];
    for (const snap of gen) snaps.push(snap);
    setSnapshots(snaps);
    setHasRun(true);
  }, [algo, canvasData, params, player]);

  // ── Reset canvas ──────────────────────────────────────────────────────────
  const resetCanvas = useCallback(() => {
    player.reset();
    setSnapshots([]);
    setHasRun(false);
    setCanvasData(algo.initState(params));
  }, [algo, params, player]);

  // ── Param change (resets run) ─────────────────────────────────────────────
  const handleParamChange = useCallback(
    (key: string, value: number | string) => {
      setParams((prev) => ({ ...prev, [key]: value }));
    },
    []
  );

  // ── Click on canvas (delegated to the algorithm module) ──────────────────
  const handleCanvasClick = useCallback(
    (wx: number, wy: number) => {
      if (hasRun) return; // don't add points mid-run
      if (!algo.onCanvasClick) return;
      const updated = algo.onCanvasClick(canvasData, wx, wy, params);
      if (updated) setCanvasData(updated);
    },
    [algo, hasRun, canvasData, params]
  );

  // ── Viz primitives ─────────────────────────────────────────────────────────
  const viz = useMemo(() => {
    if (currentSnapshot) return currentSnapshot.viz;
    if (algo.getInitialViz) return algo.getInitialViz(canvasData, params);
    return [];
  }, [currentSnapshot, algo, canvasData, params]);

  const handlesClicks = Boolean(algo.onCanvasClick);

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center justify-between px-5 py-3 border-b border-neutral-800 shrink-0">
        <div>
          <h2 className="text-sm font-semibold text-white">{meta.name}</h2>
          <p className="text-xs text-neutral-500 mt-0.5">{meta.category}</p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={resetCanvas}
            title="Reset canvas"
            className="flex items-center gap-1.5 text-xs text-neutral-400 hover:text-white border border-neutral-700 hover:border-neutral-500 px-2.5 py-1.5 rounded transition-colors"
          >
            <RefreshCw size={12} />
            Reset
          </button>
          <button
            onClick={run}
            className="flex items-center gap-1.5 text-xs font-medium bg-indigo-600 hover:bg-indigo-500 text-white px-3 py-1.5 rounded transition-colors"
          >
            Run
          </button>
        </div>
      </div>

      {/* Main body */}
      <div className="flex flex-1 min-h-0">
        {/* Left: Canvas */}
        <div ref={containerRef} className="flex-1 relative min-w-0">
          <VizCanvas
            primitives={viz}
            width={canvasSize.width}
            height={canvasSize.height}
            className="absolute inset-0 w-full h-full"
            onCanvasClick={handlesClicks ? handleCanvasClick : undefined}
          />
          {!hasRun && handlesClicks && (
            <div className="absolute bottom-3 left-1/2 -translate-x-1/2 flex items-center gap-1.5 text-xs text-neutral-500 bg-neutral-900/80 px-3 py-1.5 rounded-full pointer-events-none">
              <MousePointerClick size={12} />
              Click to add points · then press Run
            </div>
          )}
        </div>

        {/* Right: Controls */}
        <div className="w-72 shrink-0 flex flex-col border-l border-neutral-800 overflow-y-auto">
          {/* About */}
          <div className="px-4 py-4 border-b border-neutral-800">
            <div className="flex items-start gap-2">
              <Info size={13} className="text-neutral-500 mt-0.5 shrink-0" />
              <p className="text-xs text-neutral-500 leading-relaxed">{meta.description}</p>
            </div>
          </div>

          {/* Params */}
          <div className="px-4 py-4 border-b border-neutral-800">
            <p className="text-xs font-semibold uppercase tracking-widest text-neutral-500 mb-3">
              Parameters
            </p>
            <ParamPanel
              params={meta.params}
              values={params}
              onChange={handleParamChange}
              disabled={hasRun}
            />
            {hasRun && (
              <p className="text-xs text-neutral-600 mt-2">
                Reset to change parameters.
              </p>
            )}
          </div>

          {/* Explanation */}
          <div className="px-4 py-4 flex-1">
            <ExplanationPanel
              explanation={currentSnapshot?.explanation ?? ""}
              step={player.currentStep}
              total={snapshots.length}
            />
          </div>
        </div>
      </div>

      {/* Player bar */}
      <Player player={player} />
    </div>
  );
}
