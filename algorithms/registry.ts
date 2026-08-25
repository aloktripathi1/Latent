import type { AlgoModule } from "@/lib/types";
import kmeans from "./kmeans";
import perceptron from "./perceptron";
import mlp from "./mlp-xor";
import som from "./som";
import pca from "./pca";
import tsne from "./tsne";

// Drop a new file in algorithms/ and add it here — it appears in the nav.
const REGISTRY: AlgoModule[] = [
  kmeans as unknown as AlgoModule,
  perceptron as unknown as AlgoModule,
  mlp as unknown as AlgoModule,
  som as unknown as AlgoModule,
  pca as unknown as AlgoModule,
  tsne as unknown as AlgoModule,
];

export default REGISTRY;

export function getAlgo(id: string): AlgoModule | undefined {
  return REGISTRY.find((a) => a.meta.id === id);
}
