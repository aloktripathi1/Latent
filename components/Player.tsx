"use client";
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  RotateCcw,
  Gauge,
} from "lucide-react";
import type { PlayerControls, PlayerState } from "@/lib/usePlayer";

interface Props {
  player: PlayerState & PlayerControls;
}

const SPEEDS = [0.25, 0.5, 1, 2, 4];

export default function Player({ player }: Props) {
  const {
    snapshots,
    currentStep,
    status,
    speed,
    play,
    pause,
    reset,
    stepBack,
    stepForward,
    scrubTo,
    setSpeed,
  } = player;

  const total = snapshots.length;
  const isPlaying = status === "playing";
  const isEmpty = total === 0;

  return (
    <div className="flex flex-col gap-2 px-4 py-3 bg-neutral-900 border-t border-neutral-700 select-none">
      {/* Scrubber */}
      <div className="flex items-center gap-3">
        <span className="text-xs text-neutral-400 w-8 text-right tabular-nums">
          {total > 0 ? currentStep + 1 : 0}
        </span>
        <input
          type="range"
          className="flex-1 h-1.5 accent-indigo-500 cursor-pointer disabled:cursor-not-allowed"
          min={0}
          max={Math.max(total - 1, 0)}
          value={currentStep}
          disabled={isEmpty}
          onChange={(e) => scrubTo(Number(e.target.value))}
        />
        <span className="text-xs text-neutral-400 w-8 tabular-nums">
          {total}
        </span>
      </div>

      {/* Controls */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1">
          <IconBtn onClick={reset} title="Reset" disabled={isEmpty}>
            <RotateCcw size={15} />
          </IconBtn>
          <IconBtn onClick={stepBack} title="Step back" disabled={isEmpty || currentStep === 0}>
            <SkipBack size={15} />
          </IconBtn>
          <button
            onClick={isPlaying ? pause : play}
            disabled={isEmpty}
            title={isPlaying ? "Pause" : "Play"}
            className="flex items-center justify-center w-8 h-8 rounded-full bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed transition-colors text-white"
          >
            {isPlaying ? <Pause size={15} /> : <Play size={15} />}
          </button>
          <IconBtn
            onClick={stepForward}
            title="Step forward"
            disabled={isEmpty || currentStep >= total - 1}
          >
            <SkipForward size={15} />
          </IconBtn>
        </div>

        {/* Speed */}
        <div className="flex items-center gap-2">
          <Gauge size={13} className="text-neutral-500" />
          <div className="flex gap-0.5">
            {SPEEDS.map((s) => (
              <button
                key={s}
                onClick={() => setSpeed(s)}
                className={`text-xs px-1.5 py-0.5 rounded transition-colors ${
                  speed === s
                    ? "bg-indigo-600 text-white"
                    : "text-neutral-400 hover:text-white hover:bg-neutral-700"
                }`}
              >
                {s}×
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

function IconBtn({
  children,
  onClick,
  title,
  disabled,
}: {
  children: React.ReactNode;
  onClick: () => void;
  title: string;
  disabled?: boolean;
}) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      title={title}
      className="flex items-center justify-center w-8 h-8 rounded text-neutral-300 hover:text-white hover:bg-neutral-700 disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
    >
      {children}
    </button>
  );
}
