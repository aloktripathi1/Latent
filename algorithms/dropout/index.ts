import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";
import { mulberry32, sigmoid } from "../_shared";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface DropoutMLP {
  layers: number[]; // e.g. [4, 5, 5, 3]
  weights: number[][][]; // weights[L][i][j] from layer L unit i to layer L+1 unit j
  biases: number[][]; // biases[L][j] for layer L+1 unit j
}

export interface DropoutPass {
  masks: boolean[][]; // masks[L][j] = is unit j in layer L+1 active?
  activations: number[][]; // activations per layer (input, h1, h2, output)
  output: number[];
}

export interface DropoutData {
  mlp: DropoutMLP;
  /** fixed input */
  input: number[];
  /** one fixed pass to compare against */
  noDropoutPass: DropoutPass;
  /** N sample forward passes at the given dropout rate */
  samplePasses: DropoutPass[];
  /** current dropout rate */
  rate: number;
}

export interface DropoutParams {
  rate: number; // 0..80 (percent)
  numPasses: number; // 1..6
}

// ─── Helpers ────────────────────────────────────────────────────────────────

function randMat(rng: () => number, rows: number, cols: number, scale = 0.5): number[][] {
  const m: number[][] = [];
  for (let i = 0; i < rows; i++) {
    const row: number[] = [];
    for (let j = 0; j < cols; j++) row.push((rng() - 0.5) * scale);
    m.push(row);
  }
  return m;
}

function makeMLP(rng: () => number): DropoutMLP {
  const layers = [4, 5, 5, 3];
  const weights: number[][][] = [];
  const biases: number[][] = [];
  for (let L = 0; L < layers.length - 1; L++) {
    weights.push(randMat(rng, layers[L], layers[L + 1], 1.0));
    biases.push(new Array(layers[L + 1]).fill(0));
  }
  return { layers, weights, biases };
}

function forward(
  mlp: DropoutMLP,
  input: number[],
  masks: boolean[][] | null,
  rescale: boolean
): { activations: number[][]; output: number[] } {
  const activations: number[][] = [input.slice()];
  let cur = input;
  for (let L = 0; L < mlp.weights.length; L++) {
    const next: number[] = new Array(mlp.layers[L + 1]).fill(0);
    for (let j = 0; j < next.length; j++) {
      let z = mlp.biases[L][j];
      for (let i = 0; i < cur.length; i++) {
        z += mlp.weights[L][i][j] * cur[i];
      }
      next[j] = sigmoid(z);
    }
    if (masks && L < masks.length) {
      // Dropout on hidden activations
      let kept = 0;
      for (let j = 0; j < next.length; j++) {
        if (!masks[L][j]) {
          next[j] = 0;
        } else {
          kept++;
        }
      }
      // Inverted dropout rescaling: divide by keep probability (training-time)
      if (rescale && kept > 0) {
        const keepProb = kept / next.length;
        for (let j = 0; j < next.length; j++) next[j] /= keepProb;
      }
    }
    activations.push(next);
    cur = next;
  }
  return { activations, output: cur };
}

function genMasks(mlp: DropoutMLP, rate: number, rng: () => number): boolean[][] {
  const masks: boolean[][] = [];
  for (let L = 0; L < mlp.layers.length - 2; L++) {
    // Dropout on hidden layers only
    const m: boolean[] = [];
    for (let j = 0; j < mlp.layers[L + 1]; j++) m.push(rng() >= rate);
    masks.push(m);
  }
  return masks;
}

// ─── Layout: compute (x, y) for each unit on the canvas ────────────────────

function unitPositions(mlp: DropoutMLP): { x: number; y: number }[][] {
  const result: { x: number; y: number }[][] = [];
  const xMargin = 0.10;
  const yMargin = 0.10;
  const xSpan = 1 - 2 * xMargin;
  const ySpan = 1 - 2 * yMargin;
  for (let L = 0; L < mlp.layers.length; L++) {
    const layerPos: { x: number; y: number }[] = [];
    const x = xMargin + (L / (mlp.layers.length - 1)) * xSpan;
    const n = mlp.layers[L];
    for (let j = 0; j < n; j++) {
      const y = yMargin + ((j + 0.5) / n) * ySpan;
      layerPos.push({ x, y });
    }
    result.push(layerPos);
  }
  return result;
}

// ─── Viz ────────────────────────────────────────────────────────────────────

function buildViz(data: DropoutData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];
  const mlp = data.mlp;
  const positions = unitPositions(mlp);

  // First draw no-dropout pass edges (dim background)
  for (const pass of [data.noDropoutPass, ...data.samplePasses]) {
    // Pass header text per sub-canvas
    const isRef = pass === data.noDropoutPass;
    const a = pass.activations;
    for (let L = 0; L < mlp.weights.length; L++) {
      for (let i = 0; i < a[L].length; i++) {
        for (let j = 0; j < a[L + 1].length; j++) {
          const p1 = positions[L][i];
          const p2 = positions[L + 1][j];
          // For sample passes, skip edges where dest unit was dropped
          if (!isRef && pass.masks[L] && !pass.masks[L][j]) continue;
          prims.push({
            kind: "line",
            x1: p1.x,
            y1: p1.y,
            x2: p2.x,
            y2: p2.y,
            color: isRef ? "rgba(148,163,184,0.10)" : "rgba(245,158,11,0.18)",
            width: 0.6,
          });
        }
      }
    }
  }

  // For each pass, draw nodes; the active/inactive state colors each unit
  for (let pIdx = 0; pIdx < [data.noDropoutPass, ...data.samplePasses].length; pIdx++) {
    const pass = pIdx === 0 ? data.noDropoutPass : data.samplePasses[pIdx - 1];
    const isRef = pIdx === 0;
    for (let L = 0; L < mlp.layers.length; L++) {
      const a = pass.activations[L];
      const pos = positions[L];
      for (let j = 0; j < a.length; j++) {
        const act = Math.max(0.05, Math.min(1, a[j]));
        // Check if dropped (only hidden layers with masks)
        const dropped =
          !isRef && L > 0 && L < mlp.layers.length - 1 && pass.masks[L - 1] && !pass.masks[L - 1][j];
        if (dropped) {
          // Dim ghost
          prims.push({
            kind: "point",
            x: pos[j].x,
            y: pos[j].y,
            color: "#1f2937",
            radius: 5,
          });
        } else {
          // Color by activation intensity
          prims.push({
            kind: "point",
            x: pos[j].x,
            y: pos[j].y,
            color: isRef ? "#22d3ee" : "#f59e0b",
            radius: 4 + 4 * act,
          });
        }
      }
    }
  }

  // Labels
  prims.push({
    kind: "text",
    x: 0.01,
    y: 0.98,
    text: `Dropout rate p=${(data.rate * 100).toFixed(0)}% · orange = sample pass · cyan = reference (p=0)`,
    color: "#94a3b8",
    size: 10,
  });

  prims.push({
    kind: "text",
    x: 0.01,
    y: 0.04,
    text: `Same input, ${data.samplePasses.length} random dropout masks — each sample uses a different sub-network.`,
    color: "#cbd5e1",
    size: 10,
  });

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const dropoutAlgo: AlgoModule<DropoutData, DropoutParams> = {
  meta: {
    id: "dropout",
    name: "Dropout Regularization",
    category: "Neural Networks",
    description:
      "Dropout randomly zeros hidden units during training. Each forward pass uses a different random sub-network, which prevents co-adaptation and acts like ensemble averaging at test time. Here we run the same input through several random masks and compare against the full (no-dropout) reference.",
    params: [
      {
        key: "rate",
        label: "Dropout rate",
        type: "range",
        min: 0,
        max: 80,
        step: 5,
        default: 40,
      },
      {
        key: "numPasses",
        label: "Sample passes",
        type: "range",
        min: 1,
        max: 6,
        step: 1,
        default: 3,
      },
    ],
  },

  initState(params) {
    const rng = mulberry32(7);
    const mlp = makeMLP(rng);
    const input = [0.2, 0.7, 0.4, 0.9];
    const rate = Number(params.rate) / 100;
    const numPasses = Math.max(1, Math.min(6, Number(params.numPasses)));

    const noDropoutPass: DropoutPass = (() => {
      const { activations, output } = forward(mlp, input, null, false);
      return {
        masks: mlp.layers.slice(1, -1).map((n) => new Array(n).fill(true)),
        activations,
        output,
      };
    })();

    const samplePasses: DropoutPass[] = [];
    for (let i = 0; i < numPasses; i++) {
      const masks = genMasks(mlp, rate, mulberry32(i + 1));
      const { activations, output } = forward(mlp, input, masks, true);
      samplePasses.push({ masks, activations, output });
    }

    return { mlp, input, noDropoutPass, samplePasses, rate };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(_data, _wx, _wy) {
    return null;
  },

  *stepGenerator(data, params) {
    const d: DropoutData = {
      mlp: data.mlp,
      input: data.input.slice(),
      noDropoutPass: clonePass(data.noDropoutPass),
      samplePasses: data.samplePasses.map(clonePass),
      rate: data.rate,
    };
    const numPasses = d.samplePasses.length;

    let step = 0;
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Setup.** A 4-5-5-3 MLP, fixed input, fixed weights. ` +
        `The cyan reference is a normal forward pass (p=0). The orange samples use ` +
        `random masks at p=${(d.rate * 100).toFixed(0)}%, applied to hidden layers only, ` +
        `with inverted dropout rescaling (÷keep_prob).`,
    } satisfies AlgoSnapshot;

    // Re-roll masks one at a time so the user sees each sample appear
    for (let i = 0; i < numPasses; i++) {
      const masks = genMasks(d.mlp, d.rate, mulberry32(i + 1 + step * 1000));
      const { activations, output } = forward(d.mlp, d.input, masks, true);
      d.samplePasses[i] = { masks, activations, output };
      yield {
        step: step++,
        data: clone(d),
        viz: buildViz(d),
        explanation:
          `**Sample pass ${i + 1}/${numPasses}.** A new random mask zeroes ~${(d.rate * 100).toFixed(0)}% of hidden units. ` +
          `Output: [${output.map((v) => v.toFixed(2)).join(", ")}].`,
      } satisfies AlgoSnapshot;
    }

    const outputs = d.samplePasses.map((p) => p.output);
    const mean = outputs[0].map((_, j) => outputs.reduce((s, o) => s + o[j], 0) / outputs.length);
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Done.** ${numPasses} random sub-networks averaged ≈ [${mean.map((v) => v.toFixed(2)).join(", ")}]. ` +
        `Dropout effectively trains an exponential ensemble — at test time you use the full network ` +
        `and the rescaling keeps the expected activations consistent.`,
    } satisfies AlgoSnapshot;
  },
};

function clonePass(p: DropoutPass): DropoutPass {
  return {
    masks: p.masks.map((m) => m.slice()),
    activations: p.activations.map((a) => a.slice()),
    output: p.output.slice(),
  };
}

function clone(d: DropoutData): DropoutData {
  return {
    mlp: d.mlp,
    input: d.input.slice(),
    noDropoutPass: clonePass(d.noDropoutPass),
    samplePasses: d.samplePasses.map(clonePass),
    rate: d.rate,
  };
}

export default dropoutAlgo;