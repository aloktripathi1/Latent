import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";
import { clampWorld, mulberry32, sigmoid } from "../_shared";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface AEWeights {
  /** encoder W: 16×3 */
  encW: number[][];
  /** encoder b: 3 */
  encB: number[];
  /** decoder W: 3×16 */
  decW: number[][];
  /** decoder b: 16 */
  decB: number[];
}

export interface AEData {
  weights: AEWeights;
  /** one example to train on */
  example: number[];
  /** running loss curve */
  lossHist: number[];
  /** epoch counter */
  epoch: number;
  /** latest activations (for viz) */
  activations: {
    encZ: number[];
    encA: number[];
    decZ: number[];
    out: number[];
  };
}

export interface AEParams {
  learningRate: number; // /100
  epochs: number; // 50..1000
  example: number; // index 0..3 of pre-baked patterns
}

// ─── Pre-baked example "images" (16 pixels, range [0,1]) ────────────────────

function makeExample(idx: number): number[] {
  const e = new Array(16).fill(0);
  if (idx === 0) {
    // Vertical bar
    for (let i = 4; i < 12; i++) e[i] = 1;
  } else if (idx === 1) {
    // Horizontal bar
    for (let i = 0; i < 4; i++) e[i * 4 + 1] = 1;
  } else if (idx === 2) {
    // Diagonal
    for (let i = 0; i < 4; i++) e[i * 4 + i] = 1;
  } else {
    // Two bumps
    e[2] = 1;
    e[3] = 1;
    e[6] = 1;
    e[7] = 1;
    e[10] = 1;
    e[11] = 1;
  }
  return e;
}

// ─── Forward pass ───────────────────────────────────────────────────────────

interface AEActivations {
  encZ: number[];
  encA: number[];
  decZ: number[];
  out: number[];
}

function forward(input: number[], w: AEWeights): AEActivations {
  const encZ: number[] = new Array(3).fill(0);
  const encA: number[] = new Array(3).fill(0);
  for (let i = 0; i < 3; i++) {
    let z = w.encB[i];
    for (let k = 0; k < 16; k++) z += w.encW[k][i] * input[k];
    encZ[i] = z;
    encA[i] = sigmoid(z);
  }
  const decZ: number[] = new Array(16).fill(0);
  const out: number[] = new Array(16).fill(0);
  for (let k = 0; k < 16; k++) {
    let z = w.decB[k];
    for (let i = 0; i < 3; i++) z += w.decW[i][k] * encA[i];
    decZ[k] = z;
    out[k] = sigmoid(z);
  }
  return { encZ, encA, decZ, out };
}

/** ∂L/∂z for sigmoid + MSE: (out - target) * out * (1 - out) */
function backward(
  input: number[],
  target: number[],
  w: AEWeights,
  acts: AEActivations,
  lr: number
): number {
  let loss = 0;
  // Output gradient (MSE on sigmoid output)
  const dZout = new Array(16).fill(0);
  for (let k = 0; k < 16; k++) {
    const o = acts.out[k];
    const d = o - target[k];
    loss += 0.5 * d * d;
    dZout[k] = d * o * (1 - o);
  }
  loss /= 16;

  // Decoder weight gradient: dL/dWdec[i][k] = dZout[k] * encA[i]
  const dZenc = new Array(3).fill(0);
  for (let i = 0; i < 3; i++) {
    for (let k = 0; k < 16; k++) {
      const g = dZout[k] * acts.encA[i];
      w.decW[i][k] -= lr * g;
      dZenc[i] += dZout[k] * w.decW[i][k];
    }
  }
  for (let k = 0; k < 16; k++) w.decB[k] -= lr * dZout[k];

  // Hidden z gradient
  for (let i = 0; i < 3; i++) {
    const a = acts.encA[i];
    const dz = dZenc[i] * a * (1 - a);
    for (let k = 0; k < 16; k++) {
      w.encW[k][i] -= lr * dz * input[k];
    }
    w.encB[i] -= lr * dz;
  }
  return loss;
}

// ─── Viz ────────────────────────────────────────────────────────────────────

function drawRow(
  prims: VizPrimitive[],
  vals: number[],
  x: number,
  y: number,
  w: number,
  h: number,
  color: string,
  target?: number[]
) {
  const n = vals.length;
  const cellW = w / n;
  for (let i = 0; i < n; i++) {
    const v = clampWorld(vals[i]);
    const c = Math.max(0.05, Math.min(0.95, v));
    prims.push({
      kind: "region",
      points: [
        { x: x + i * cellW, y: y },
        { x: x + (i + 1) * cellW, y: y },
        { x: x + (i + 1) * cellW, y: y + h * c },
        { x: x + i * cellW, y: y + h * c },
      ],
      color,
      opacity: 0.6,
    });
    // Bar background (the empty space)
    prims.push({
      kind: "region",
      points: [
        { x: x + i * cellW, y: y + h * c },
        { x: x + (i + 1) * cellW, y: y + h * c },
        { x: x + (i + 1) * cellW, y: y + h },
        { x: x + i * cellW, y: y + h },
      ],
      color: "#1e293b",
      opacity: 0.5,
    });
    // Target line
    if (target) {
      const ty = y + h * Math.max(0.05, Math.min(0.95, target[i]));
      prims.push({
        kind: "line",
        x1: x + i * cellW,
        y1: ty,
        x2: x + (i + 1) * cellW,
        y2: ty,
        color: "#f59e0b",
        width: 1,
      });
    }
  }
}

function drawLossCurve(
  prims: VizPrimitive[],
  history: number[],
  x: number,
  y: number,
  w: number,
  h: number
) {
  if (history.length < 2) return;
  let mx = -Infinity;
  for (const v of history) if (v > mx) mx = v;
  const peak = mx || 1;
  const pts: [number, number][] = history.map((v, i) => [
    x + (i / (history.length - 1)) * w,
    y + h - (v / peak) * h,
  ]);
  for (let i = 0; i < pts.length - 1; i++) {
    prims.push({
      kind: "line",
      x1: pts[i][0],
      y1: pts[i][1],
      x2: pts[i + 1][0],
      y2: pts[i + 1][1],
      color: "#22d3ee",
      width: 1.2,
    });
  }
}

function buildViz(data: AEData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];

  // Row 1 (top): INPUT
  drawRow(prims, data.example, 0.05, 0.86, 0.4, 0.10, "#22d3ee");
  prims.push({
    kind: "text",
    x: 0.05,
    y: 0.97,
    text: "INPUT (target)",
    color: "#94a3b8",
    size: 9,
  });

  // Row 2 (middle): BOTTLENECK (3 units)
  for (let i = 0; i < 3; i++) {
    const v = clampWorld(data.activations.encA[i]);
    prims.push({
      kind: "region",
      points: [
        { x: 0.13 + i * 0.08, y: 0.55 },
        { x: 0.13 + i * 0.08 + 0.06, y: 0.55 },
        { x: 0.13 + i * 0.08 + 0.06, y: 0.55 + 0.20 * v },
        { x: 0.13 + i * 0.08, y: 0.55 + 0.20 * v },
      ],
      color: "#a3e635",
      opacity: 0.7,
    });
    prims.push({
      kind: "text",
      x: 0.13 + i * 0.08,
      y: 0.50,
      text: `z${i + 1}`,
      color: "#94a3b8",
      size: 9,
    });
  }
  prims.push({
    kind: "text",
    x: 0.05,
    y: 0.81,
    text: "BOTTLENECK (3)",
    color: "#94a3b8",
    size: 9,
  });

  // Row 3 (bottom): RECONSTRUCTION
  drawRow(
    prims,
    data.activations.out,
    0.55,
    0.86,
    0.4,
    0.10,
    "#10b981",
    data.example
  );
  prims.push({
    kind: "text",
    x: 0.55,
    y: 0.97,
    text: "RECONSTRUCTION",
    color: "#94a3b8",
    size: 9,
  });

  // Loss curve
  drawLossCurve(prims, data.lossHist, 0.05, 0.05, 0.4, 0.30);
  prims.push({
    kind: "text",
    x: 0.05,
    y: 0.04,
    text: `MSE loss (last: ${(data.lossHist[data.lossHist.length - 1] ?? 0).toFixed(3)})`,
    color: "#94a3b8",
    size: 9,
  });

  // Status
  prims.push({
    kind: "text",
    x: 0.55,
    y: 0.04,
    text: `Epoch ${data.epoch} — autoencoder compresses 16→3→16 with sigmoid activations and MSE loss.`,
    color: "#cbd5e1",
    size: 10,
  });

  // Connecting lines: input → bottleneck
  for (let i = 0; i < 16; i++) {
    const x1 = 0.05 + (i + 0.5) * (0.4 / 16);
    const y1 = 0.86;
    for (let j = 0; j < 3; j++) {
      const x2 = 0.13 + j * 0.08 + 0.03;
      const y2 = 0.55 + 0.20 * data.activations.encA[j];
      prims.push({
        kind: "line",
        x1,
        y1,
        x2,
        y2,
        color: "rgba(163,230,53,0.15)",
        width: 0.4,
      });
    }
  }
  // bottleneck → reconstruction
  for (let j = 0; j < 3; j++) {
    const x1 = 0.13 + j * 0.08 + 0.03;
    const y1 = 0.55;
    for (let i = 0; i < 16; i++) {
      const x2 = 0.55 + (i + 0.5) * (0.4 / 16);
      const y2 = 0.86;
      prims.push({
        kind: "line",
        x1,
        y1,
        x2,
        y2,
        color: "rgba(16,185,129,0.15)",
        width: 0.4,
      });
    }
  }

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const autoencoder: AlgoModule<AEData, AEParams> = {
  meta: {
    id: "autoencoder",
    name: "Autoencoder",
    category: "Neural Networks",
    description:
      "A 16 → 3 → 16 autoencoder with sigmoid activations, trained to reconstruct its input. The bottleneck forces a compressed representation; the reconstruction (green bars) tries to match the input (blue bars + amber target lines). Watch the MSE loss curve drop as the network learns.",
    params: [
      {
        key: "learningRate",
        label: "Learning rate",
        type: "range",
        min: 1,
        max: 80,
        step: 1,
        default: 30,
      },
      {
        key: "epochs",
        label: "Epochs",
        type: "range",
        min: 50,
        max: 1500,
        step: 50,
        default: 500,
      },
      {
        key: "example",
        label: "Example pattern",
        type: "select",
        options: [
          { value: 0, label: "Vertical bar" },
          { value: 1, label: "Horizontal bar" },
          { value: 2, label: "Diagonal" },
          { value: 3, label: "Two bumps" },
        ],
        default: 0,
      },
    ],
  },

  initState(params) {
    const rng = mulberry32(42);
    const encW: number[][] = [];
    for (let k = 0; k < 16; k++) {
      const row: number[] = [];
      for (let i = 0; i < 3; i++) row.push((rng() - 0.5) * 0.5);
      encW.push(row);
    }
    const encB = [0, 0, 0];
    const decW: number[][] = [];
    for (let i = 0; i < 3; i++) {
      const row: number[] = [];
      for (let k = 0; k < 16; k++) row.push((rng() - 0.5) * 0.5);
      decW.push(row);
    }
    const decB = new Array(16).fill(0);
    const example = makeExample(Number(params.example));
    const acts = forward(example, { encW, encB, decW, decB });
    return {
      weights: { encW, encB, decW, decB },
      example,
      lossHist: [],
      epoch: 0,
      activations: acts,
    };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(_data, _wx, _wy) {
    return null;
  },

  *stepGenerator(data, params) {
    const lr = Number(params.learningRate) / 100;
    const max = Math.max(1, Math.min(1500, Number(params.epochs)));

    const d: AEData = {
      weights: {
        encW: data.weights.encW.map((r) => r.slice()),
        encB: data.weights.encB.slice(),
        decW: data.weights.decW.map((r) => r.slice()),
        decB: data.weights.decB.slice(),
      },
      example: data.example.slice(),
      lossHist: [],
      epoch: 0,
      activations: forward(data.example, data.weights),
    };
    d.lossHist.push(epochLoss(d.example, d.weights));

    let step = 0;
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Random init.** Both rows look nothing alike — the reconstruction is junk. ` +
        `We'll backprop the MSE loss and update all weights (encoder 16×3, decoder 3×16). ` +
        `The bottleneck has only 3 units, so the network must compress information.`,
    } satisfies AlgoSnapshot;

    const sampleEvery = Math.max(1, Math.floor(max / 60));
    for (let e = 1; e <= max; e++) {
      const loss = backward(d.example, d.example, d.weights, forward(d.example, d.weights), lr);
      d.lossHist.push(loss);
      d.epoch = e;
      d.activations = forward(d.example, d.weights);

      if (e === max || e % sampleEvery === 0) {
        yield {
          step: step++,
          data: clone(d),
          viz: buildViz(d),
          explanation:
            `**Epoch ${e}/${max}.** MSE loss = ${loss.toFixed(4)}. ` +
            `Bottleneck activations: (${d.activations.encA.map((v) => v.toFixed(2)).join(", ")}). ` +
            `Notice the reconstruction bars growing toward the target.`,
        } satisfies AlgoSnapshot;
      }
    }

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Done.** Final MSE = ${d.lossHist[d.lossHist.length - 1].toFixed(4)}. ` +
        `With only 3 hidden units, the network must learn a meaningful 3-D code for the input pattern.`,
    } satisfies AlgoSnapshot;
  },
};

function epochLoss(input: number[], w: AEWeights): number {
  const { out } = forward(input, w);
  let s = 0;
  for (let k = 0; k < 16; k++) {
    const d = out[k] - input[k];
    s += 0.5 * d * d;
  }
  return s / 16;
}

function clone(d: AEData): AEData {
  return {
    weights: {
      encW: d.weights.encW.map((r) => r.slice()),
      encB: d.weights.encB.slice(),
      decW: d.weights.decW.map((r) => r.slice()),
      decB: d.weights.decB.slice(),
    },
    example: d.example.slice(),
    lossHist: d.lossHist.slice(),
    epoch: d.epoch,
    activations: {
      encZ: d.activations.encZ.slice(),
      encA: d.activations.encA.slice(),
      decZ: d.activations.decZ.slice(),
      out: d.activations.out.slice(),
    },
  };
}

export default autoencoder;