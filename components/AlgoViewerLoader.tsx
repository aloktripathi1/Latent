"use client";
import { getAlgo } from "@/algorithms/registry";
import AlgoViewer from "./AlgoViewer";

export default function AlgoViewerLoader({ algoId }: { algoId: string }) {
  const algo = getAlgo(algoId);
  if (!algo) return <div className="flex-1 flex items-center justify-center text-neutral-500">Algorithm not found.</div>;
  return <AlgoViewer algo={algo} />;
}
