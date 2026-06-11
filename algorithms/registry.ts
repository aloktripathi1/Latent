import type { AlgoModule } from "@/lib/types";
import kmeans from "./kmeans";

// Drop a new file in algorithms/ and add it here — it appears in the nav.
const REGISTRY: AlgoModule[] = [
  kmeans as unknown as AlgoModule,
];

export default REGISTRY;

export function getAlgo(id: string): AlgoModule | undefined {
  return REGISTRY.find((a) => a.meta.id === id);
}
