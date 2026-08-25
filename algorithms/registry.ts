import type { AlgoModule } from "@/lib/types";
import kmeans from "./kmeans";
import perceptron from "./perceptron";
import mlp from "./mlp-xor";
import som from "./som";
import pca from "./pca";
import tsne from "./tsne";
import gradientDescent from "./gradient-descent";
import conv2d from "./conv2d";
import autoencoder from "./autoencoder";
import dropout from "./dropout";
import rnn from "./rnn";
import lstm from "./lstm";
import transformer from "./transformer-attention";
import vae from "./vae";
import gan from "./gan";
import diffusion from "./diffusion";

// Drop a new file in algorithms/ and add it here — it appears in the nav.
const REGISTRY: AlgoModule[] = [
  kmeans as unknown as AlgoModule,
  perceptron as unknown as AlgoModule,
  mlp as unknown as AlgoModule,
  som as unknown as AlgoModule,
  pca as unknown as AlgoModule,
  tsne as unknown as AlgoModule,
  gradientDescent as unknown as AlgoModule,
  conv2d as unknown as AlgoModule,
  autoencoder as unknown as AlgoModule,
  dropout as unknown as AlgoModule,
  rnn as unknown as AlgoModule,
  lstm as unknown as AlgoModule,
  transformer as unknown as AlgoModule,
  vae as unknown as AlgoModule,
  gan as unknown as AlgoModule,
  diffusion as unknown as AlgoModule,
];

export default REGISTRY;

export function getAlgo(id: string): AlgoModule | undefined {
  return REGISTRY.find((a) => a.meta.id === id);
}