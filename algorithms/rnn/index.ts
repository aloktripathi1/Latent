import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";
import { mulberry32, sigmoid, clampWorld } from "../_shared";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface RNNWeights {
  Wxh: number[][]; // input → hidden (1×H)
  Whh: number[][]; // hidden → hidden (H×H)
  Why: number[][]; // hidden → output (H×1)
  bh: number[];
  by: number[];
}

export interface RNNState {
  weights: RNNWeights;
  /** input sequence (length T) of scalars in [0,1] */
  input: number[];
  /** hidden states h_t for t = 0..T-1 */
  hidden: number[][];
  /** outputs y_t for t = 0..T-1 */
  outputs: number[];
  /** current step t (the cell being unrolled) */
  t: number;
}

export interface RNNParams {
  hiddenSize: number; // 4..10
  inputScale: number; // 5..30 (controls amplitude of inputs)
}

// ─── Helpers ────────────────────────────────────────────────────────────────

function makeWeights(rng: () => number, H: number): RNNWeights {
  const small = (rows: number, cols: number) => {
    const m: number[][] = [];
    for (let i = 0; i < rows; i++) {
      const row: number[] = [];
      for (let j = 0; j < cols; j++) row.push((rng() - 0.5) * 0.6);
      m.push(row);
    }
    return m;
  };
  return {
    Wxh: small(1, H),
    Whh: small(H, H),
    Why: small(H, 1),
    bh: new Array(H).fill(0),
    by: [0],
  };
}

function vecMul(W: number[][], v: number[]): number[] {
  const out = new Array(W.length).fill(0);
  for (let i = 0; i < W.length; i++) {
    for (let j = 0; j < v.length; j++) out[i] += W[i][j] * v[j];
  }
  return out;
}

function vecAdd(a: number[], b: number[]): number[] {
  return a.map((v, i) => v + b[i]);
}

function vecSigmoid(v: number[]): number[] {
  return v.map(sigmoid);
}

/** One RNN step: h_t = σ(W_xh · x_t + W_hh · h_{t-1} + b_h); y_t = σ(W_hy · h_t + b_y) */
function rnnStep(
  W: RNNWeights,
  x: number,
  h: number[]
): { hNew: number[]; y: number } {
  const z1 = vecAdd(vecMul(W.Wxh, [x]), vecAdd(vecMul(W.Whh, h), W.bh));
  const hNew = vecSigmoid(z1);
  const z2 = vecAdd(vecMul(W.Why, hNew), W.by);
  const y = sigmoid(z2[0]);
  return { hNew, y };
}

// ─── Viz ────────────────────────────────────────────────────────────────────

function buildViz(data: RNNState): VizPrimitive[] {
  const prims: VizPrimitive[] = [];
  const { input, hidden, outputs, t, weights } = data;
  const T = input.length;
  const H = hidden[0].length;

  // Top: input signal as a bar/polyline over time
  const topY = 0.92;
  const xL = 0.04;
  const xR = 0.96;
  for (let i = 0; i < T; i++) {
    const x = xL + (i / (T - 1)) * (xR - xL);
    const y = topY - input[i] * 0.08;
    prims.push({
      kind: "point",
      x,
      y,
      color: "#22d3ee",
      radius: 3,
    });
    prims.push({
      kind: "line",
      x1: x,
      y1: topY,
      x2: x,
      y2: y,
      color: "rgba(34,211,238,0.4)",
      width: 1.5,
    });
  }
  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.99,
    text: "Input x_t",
    color: "#94a3b8",
    size: 9,
  });

  // Middle: hidden state heatmap (rows = hidden units, cols = time)
  // Display as a vertical strip of bars; each column t shows H values stacked
  const heatY0 = 0.30;
  const heatY1 = 0.85;
  const heatX0 = 0.04;
  const heatX1 = 0.96;
  for (let i = 0; i < T; i++) {
    const x = heatX0 + (i / (T - 1)) * (heatX1 - heatX0);
    const colW = (heatX1 - heatX0) / (T - 1) * 0.85;
    for (let h = 0; h < H; h++) {
      const a = hidden[i][h];
      const yT = heatY0 + (h / H) * (heatY1 - heatY0);
      const yB = heatY0 + ((h + 1) / H) * (heatY1 - heatY0);
      prims.push({
        kind: "region",
        points: [
          { x: x - colW / 2, y: yT },
          { x: x + colW / 2, y: yT },
          { x: x + colW / 2, y: yB },
          { x: x - colW / 2, y: yB },
        ],
        color: "#a3e635",
        opacity: 0.1 + 0.7 * a,
      });
    }
  }
  // Time cursor line
  if (t >= 0) {
    const xT = heatX0 + (t / (T - 1)) * (heatX1 - heatX0);
    prims.push({
      kind: "line",
      x1: xT,
      y1: heatY0,
      x2: xT,
      y2: heatY1,
      color: "#f59e0b",
      width: 1.5,
      dashed: true,
    });
  }
  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.29,
    text: `Hidden h_t (H=${H} units, columns = time)`,
    color: "#94a3b8",
    size: 9,
  });

  // Bottom: output prediction polyline
  const outY0 = 0.18;
  const outY1 = 0.25;
  for (let i = 0; i < T; i++) {
    const x = heatX0 + (i / (T - 1)) * (heatX1 - heatX0);
    const y = outY0 + (1 - outputs[i]) * (outY1 - outY0);
    prims.push({
      kind: "point",
      x,
      y,
      color: "#10b981",
      radius: 3,
    });
  }
  // Connect
  for (let i = 0; i < T - 1; i++) {
    const x1 = heatX0 + (i / (T - 1)) * (heatX1 - heatX0);
    const x2 = heatX0 + ((i + 1) / (T - 1)) * (heatX1 - heatX0);
    const y1 = outY0 + (1 - outputs[i]) * (outY1 - outY0);
    const y2 = outY0 + (1 - outputs[i + 1]) * (outY1 - outY0);
    prims.push({
      kind: "line",
      x1,
      y1,
      x2,
      y2,
      color: "#10b981",
      width: 1.2,
    });
  }
  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.16,
    text: "Output y_t",
    color: "#94a3b8",
    size: 9,
  });

  // Title / step counter
  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.10,
    text: `RNN unrolled · step ${t}/${T - 1} · h_t = σ(W_xh·x_t + W_hh·h_{t-1} + b_h); y_t = σ(W_hy·h_t + b_y)`,
    color: "#cbd5e1",
    size: 10,
  });

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const rnnAlgo: AlgoModule<RNNState, RNNParams> = {
  meta: {
    id: "rnn",
    name: "Recurrent Neural Network",
    category: "Neural Networks",
    description:
      "An Elman-style RNN unrolled over time. At each step the same weights (W_xh, W_hh, W_hy) are reused; the hidden state h_t carries forward information from prior inputs. The heatmap shows all H hidden units as columns over time.",
    params: [
      {
        key: "hiddenSize",
        label: "Hidden units",
        type: "range",
        min: 4,
        max: 10,
        step: 1,
        default: 6,
      },
      {
        key: "inputScale",
        label: "Input amplitude",
        type: "range",
        min: 5,
        max: 30,
        step: 1,
        default: 15,
      },
    ],
  },

  initState(params) {
    const H = Math.max(4, Math.min(10, Number(params.hiddenSize)));
    const rng = mulberry32(101);
    const weights = makeWeights(rng, H);

    const T = 16;
    const input: number[] = [];
    for (let i = 0; i < T; i++) {
      const v = 0.5 + 0.4 * Math.sin(i * 0.7) + 0.1 * Math.sin(i * 1.9);
      input.push(clampWorld(0.5 + v * Number(params.inputScale) / 100));
    }
    const hidden: number[][] = [];
    const outputs: number[] = [];
    let h = new Array(H).fill(0.5);
    hidden.push(h.slice());
    for (let i = 0; i < T; i++) {
      const { hNew, y } = rnnStep(weights, input[i], h);
      h = hNew;
      hidden.push(hNew);
      outputs.push(y);
    }
    return {
      weights,
      input,
      hidden,
      outputs,
      t: -1,
    };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(_data, _wx, _wy) {
    return null;
  },

  *stepGenerator(data, params) {
    const d: RNNState = {
      weights: data.weights,
      input: data.input.slice(),
      hidden: data.hidden.map((h) => h.slice()),
      outputs: data.outputs.slice(),
      t: -1,
    };
    const T = d.input.length;
    const H = d.hidden[0].length;

    let step = 0;
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Setup.** Length-${T} input sequence, hidden size ${H}, random but fixed weights. ` +
        `We'll re-run the unrolled forward pass step-by-step so you can see h_t evolve. ` +
        `The dashed orange line marks the current time cursor on the hidden heatmap.`,
    } satisfies AlgoSnapshot;

    let h = new Array(H).fill(0.5);
    d.hidden[0] = h.slice();

    for (let t = 0; t < T; t++) {
      const { hNew, y } = rnnStep(d.weights, d.input[t], h);
      h = hNew;
      d.hidden[t + 1] = hNew.slice();
      d.outputs[t] = y;
      d.t = t;
      yield {
        step: step++,
        data: clone(d),
        viz: buildViz(d),
        explanation:
          `**t=${t}.** x_${t}=${d.input[t].toFixed(2)} → h_${t} = σ(W_xh·x + W_hh·h_{${t - 1}} + b). ` +
          `Output y_${t}=${y.toFixed(2)}. The new column in the hidden heatmap is highlighted by the orange cursor.`,
      } satisfies AlgoSnapshot;
    }

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Done.** Hidden states evolved over ${T} steps. ` +
        `Each output is the result of every prior input — that's the power (and vanishing/exploding-gradient risk) ` +
        `of recurrence. Same weights were reused at every time step.`,
    } satisfies AlgoSnapshot;
  },
};

function clone(d: RNNState): RNNState {
  return {
    weights: d.weights,
    input: d.input.slice(),
    hidden: d.hidden.map((h) => h.slice()),
    outputs: d.outputs.slice(),
    t: d.t,
  };
}

export default rnnAlgo;