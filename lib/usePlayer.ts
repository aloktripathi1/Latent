"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import type { AlgoSnapshot } from "./types";

export type PlayerStatus = "idle" | "playing" | "paused" | "done";

export interface PlayerState {
  snapshots: AlgoSnapshot[];
  currentStep: number;
  status: PlayerStatus;
  speed: number; // steps/sec
}

export interface PlayerControls {
  play: () => void;
  pause: () => void;
  reset: () => void;
  stepForward: () => void;
  stepBack: () => void;
  scrubTo: (step: number) => void;
  setSpeed: (speed: number) => void;
}

export function usePlayer(
  snapshots: AlgoSnapshot[]
): PlayerState & PlayerControls {
  const [currentStep, setCurrentStep] = useState(0);
  const [status, setStatus] = useState<PlayerStatus>("idle");
  const [speed, setSpeedState] = useState(1);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const clearTick = () => {
    if (intervalRef.current !== null) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
  };

  const startTick = useCallback(
    (fromStep: number, spd: number) => {
      clearTick();
      let step = fromStep;
      intervalRef.current = setInterval(() => {
        step += 1;
        if (step >= snapshots.length) {
          clearTick();
          setCurrentStep(snapshots.length - 1);
          setStatus("done");
        } else {
          setCurrentStep(step);
        }
      }, 1000 / spd);
    },
    [snapshots.length]
  );

  useEffect(() => {
    return () => clearTick();
  }, []);

  // If snapshots change (new run), reset
  useEffect(() => {
    clearTick();
    setCurrentStep(0);
    setStatus("idle");
  }, [snapshots]);

  const play = useCallback(() => {
    if (snapshots.length === 0) return;
    const step = currentStep >= snapshots.length - 1 ? 0 : currentStep;
    setCurrentStep(step);
    setStatus("playing");
    startTick(step, speed);
  }, [currentStep, snapshots.length, speed, startTick]);

  const pause = useCallback(() => {
    clearTick();
    setStatus("paused");
  }, []);

  const reset = useCallback(() => {
    clearTick();
    setCurrentStep(0);
    setStatus("idle");
  }, []);

  const stepForward = useCallback(() => {
    clearTick();
    setStatus("paused");
    setCurrentStep((s) => Math.min(s + 1, snapshots.length - 1));
  }, [snapshots.length]);

  const stepBack = useCallback(() => {
    clearTick();
    setStatus("paused");
    setCurrentStep((s) => Math.max(s - 1, 0));
  }, []);

  const scrubTo = useCallback(
    (step: number) => {
      clearTick();
      setStatus("paused");
      setCurrentStep(Math.max(0, Math.min(step, snapshots.length - 1)));
    },
    [snapshots.length]
  );

  const setSpeed = useCallback(
    (spd: number) => {
      setSpeedState(spd);
      if (status === "playing") {
        startTick(currentStep, spd);
      }
    },
    [status, currentStep, startTick]
  );

  return {
    snapshots,
    currentStep,
    status,
    speed,
    play,
    pause,
    reset,
    stepForward,
    stepBack,
    scrubTo,
    setSpeed,
  };
}
