import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface XORPoint {
  x: number; // 0 or 1
  y: number; // 0 or 1
  label: 0 | 1;
}

export interface MLPState {
  /** 2x2 hidden weights: W1[i][j] = weight from input j to hidden i */
  W1: number[][];
  /** hidden biases length 2 */
  b1: number[];
  /** 2x1 output weights: W2[i] = weight from hidden i to output */
  W2: number[];
  /** output bias */
  b2: number;
  /** per-epoch training loss */
  history: number[];
}

export interface MLPData {
  mlp: MLPState;
  points: XORPoint[];
}

export interface MLPParams {
  learningRate: number;
  hiddenUnits: number; // kept as 2 for XOR (otherwise init geometry breaks the canvas layout)
  maxEpochs: number;
}

// ─── Palette ────────────────────────────────────────────────────────────────

const CLASS_0_COLOR = "#ef4444"; // red
const CLASS_1_COLOR = "#10b981"; // green
const LOSS_TEXT_COLOR = "#94a3b8";

// ─── Math ───────────────────────────────────────────────────────────────────

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}
function dsigmoid_from_y(y: number): number {
  return y * (1 - y);
}

/** Forward pass returning activations we need for backprop. */
function forward(
  x: number,
  y: number,
  mlp: MLPState
): { hIn: number[]; hOut: number[]; oIn: number; oOut: number } {
  const hIn: number[] = [];
  const hOut: number[] = [];
  for (let i = 0; i < 2; i++) {
    const zi = mlp.W1[i][0] * x + mlp.W1[i][1] * y + mlp.b1[i];
    hIn.push(zi);
    hOut.push(sigmoid(zi));
  }
  const oIn = mlp.W2[0] * hOut[0] + mlp.W2[1] * hOut[1] + mlp.b2;
  return { hIn, hOut, oIn, oOut: sigmoid(oIn) };
}

function cloneMLP(m: MLPState): MLPState {
  return {
    W1: m.W1.map((r) => r.slice()),
    b1: m.b1.slice(),
    W2: m.W2.slice(),
    b2: m.b2,
    history: m.history.slice(),
  };
}

// ─── Viz ────────────────────────────────────────────────────────────────────

/**
 * Build a coarse heatmap (GRID×GRID) showing the network's predicted P(class=1).
 * Pure sigmoid output at each cell — exactly what the network believes.
 */
function buildHeatmap(mlp: MLPState): number[][] {
  const N = 24;
  const grid: number[][] = [];
  for (let r = 0; r < N; r++) {
    const row: number[] = [];
    for (let c = 0; c < N; c++) {
      // Map cell → world coords in [0.02, 0.98]
      const wx = 0.02 + (c / (N - 1)) * 0.96;
      const wy = 0.02 + ((N - 1 - r) / (N - 1)) * 0.96;
      const { oOut } = forward(wx, wy, mlp);
      row.push(oOut);
    }
    grid.push(row);
  }
  return grid;
}

/** Tiny loss-history sparkline in the top-right corner. */
function buildLossSparkline(history: number[]): VizPrimitive[] {
  if (history.length < 2) return [];
  const prims: VizPrimitive[] = [];
  // Frame
  const x0 = 0.66;
  const y0 = 0.04;
  const w = 0.30;
  const h = 0.16;

  let maxL = -Infinity;
  for (const v of history) if (v > maxL) maxL = v;
  const peak = maxL || 1;
  const n = history.length;
  const pts: [number, number][] = history.map((v, i) => [
    x0 + (i / (n - 1)) * w,
    y0 + h - (v / peak) * h,
  ]);

  // Polyline as connected segments
  for (let i = 0; i < pts.length - 1; i++) {
    prims.push({
      kind: "line",
      x1: pts[i][0],
      y1: pts[i][1],
      x2: pts[i + 1][0],
      y2: pts[i + 1][1],
      color: "#22d3ee",
      width: 1.5,
    });
  }

  // Title + current-loss text
  prims.push({
    kind: "text",
    x: x0,
    y: y0 - 0.02,
    text: `Loss (last: ${history[history.length - 1].toFixed(3)})`,
    color: LOSS_TEXT_COLOR,
    size: 9,
  });

  return prims;
}

function buildViz(data: MLPData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];

  // Background heatmap of network's prediction
  const grid = buildHeatmap(data.mlp);
  prims.push({
    kind: "heatmap",
    grid,
    xMin: 0,
    xMax: 1,
    yMin: 0,
    yMax: 1,
    colorScale: [CLASS_0_COLOR, CLASS_1_COLOR],
  });

  // XOR training points at the four corners
  for (const p of data.points) {
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: p.label === 1 ? CLASS_1_COLOR : CLASS_0_COLOR,
      radius: 6,
    });
    // White ring for visibility against heatmap
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: "#ffffff",
      radius: 7.5,
    });
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: p.label === 1 ? CLASS_1_COLOR : CLASS_0_COLOR,
      radius: 6,
    });
  }

  // Loss sparkline overlay
  prims.push(...buildLossSparkline(data.mlp.history));

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const mlp: AlgoModule<MLPData, MLPParams> = {
  meta: {
    id: "mlp-xor",
    name: "MLP — Backprop on XOR",
    category: "Neural Networks",
    description:
      "A 2-2-1 multilayer perceptron trained with full-batch gradient descent and sigmoid activations on the XOR problem. The heatmap shows the network's predicted P(class=1) over the input space; the sparkline tracks MSE loss per epoch.",
    params: [
      {
        key: "learningRate",
        label: "Learning rate",
        type: "range",
        min: 1,
        max: 50,
        step: 1,
        default: 15,
      },
      {
        key: "maxEpochs",
        label: "Epochs",
        type: "range",
        min: 50,
        max: 2000,
        step: 50,
        default: 500,
      },
    ],
  },

  initState(_params) {
    // Xavier-ish small init
    const W1 = [
      [Math.random() * 0.6 - 0.3, Math.random() * 0.6 - 0.3],
      [Math.random() * 0.6 - 0.3, Math.random() * 0.6 - 0.3],
    ];
    const b1 = [Math.random() * 0.4 - 0.2, Math.random() * 0.4 - 0.2];
    const W2 = [Math.random() * 0.6 - 0.3, Math.random() * 0.6 - 0.3];
    const b2 = Math.random() * 0.4 - 0.2;

    return {
      mlp: { W1, b1, W2, b2, history: [] },
      // Four XOR corners — pinned away from [0,1]² extremes so the
      // heatmap grid still has cells around them.
      points: [
        { x: 0.12, y: 0.12, label: 0 },
        { x: 0.88, y: 0.12, label: 1 },
        { x: 0.12, y: 0.88, label: 1 },
        { x: 0.88, y: 0.88, label: 0 },
      ],
    };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(_data, _wx, _wy) {
    // XOR is fixed at the four corners; click is a no-op for this demo.
    return null;
  },

  *stepGenerator(data, params) {
    const lr = Number(params.learningRate);
    const maxEpochs = Math.max(1, Math.min(2000, Number(params.maxEpochs)));

    const m = cloneMLP(data.mlp);
    const points = data.points;

    let step = 0;

    const initialLoss = computeLoss(m, points);
    m.history.push(initialLoss);

    yield {
      step: step++,
      data: { mlp: cloneMLP(m), points },
      viz: buildViz({ mlp: m, points }),
      explanation:
        `**Random init.** Loss = ${initialLoss.toFixed(4)}. The network currently outputs ` +
        `roughly random sigmoid values across the input space. We'll train with backprop using MSE loss ` +
        `and sigmoid activations to fit the XOR pattern.`,
    } satisfies AlgoSnapshot;

    // Yield at every epoch, but for very long runs we sample every Nth epoch
    // to keep the snapshot count manageable.
    const sampleEvery = maxEpochs > 400 ? Math.ceil(maxEpochs / 100) : 1;

    for (let epoch = 1; epoch <= maxEpochs; epoch++) {
      // Accumulate gradients over the (tiny) batch
      let gW1 = [
        [0, 0],
        [0, 0],
      ];
      let gb1 = [0, 0];
      let gW2 = [0, 0];
      let gb2 = 0;

      for (const p of points) {
        const { hOut, oIn, oOut } = forward(p.x, p.y, m);
        // dL/d(oIn) where L = (1/2)(oOut - label)^2
        const dOin = (oOut - p.label) * dsigmoid_from_y(oOut);
        // Output layer
        gW2[0] += dOin * hOut[0];
        gW2[1] += dOin * hOut[1];
        gb2 += dOin;
        // Hidden layer
        for (let i = 0; i < 2; i++) {
          const dHin = dOin * m.W2[i] * dsigmoid_from_y(hOut[i]);
          gW1[i][0] += dHin * p.x;
          gW1[i][1] += dHin * p.y;
          gb1[i] += dHin;
        }
      }

      const N = points.length;
      m.W1[0][0] -= (lr / N) * gW1[0][0];
      m.W1[0][1] -= (lr / N) * gW1[0][1];
      m.W1[1][0] -= (lr / N) * gW1[1][0];
      m.W1[1][1] -= (lr / N) * gW1[1][1];
      m.b1[0] -= (lr / N) * gb1[0];
      m.b1[1] -= (lr / N) * gb1[1];
      m.W2[0] -= (lr / N) * gW2[0];
      m.W2[1] -= (lr / N) * gW2[1];
      m.b2 -= (lr / N) * gb2;

      const loss = computeLoss(m, points);
      m.history.push(loss);

      if (epoch === maxEpochs || epoch % sampleEvery === 0) {
        const correct = points.filter(
          (p) => (forward(p.x, p.y, m).oOut >= 0.5 ? 1 : 0) === p.label
        ).length;
        yield {
          step: step++,
          data: { mlp: cloneMLP(m), points },
          viz: buildViz({ mlp: m, points }),
          explanation:
            `**Epoch ${epoch} / ${maxEpochs}.** Loss = ${loss.toFixed(4)}. ` +
            `Correct corners: ${correct}/${points.length}. ` +
            (correct === points.length
              ? "Network has learned XOR — the heatmap shows the diagonal bands."
              : "Watch the heatmap rotate as the hidden units specialize."),
        } satisfies AlgoSnapshot;
      }
    }

    const finalLoss = computeLoss(m, points);
    const finalCorrect = points.filter(
      (p) => (forward(p.x, p.y, m).oOut >= 0.5 ? 1 : 0) === p.label
    ).length;

    yield {
      step: step++,
      data: { mlp: cloneMLP(m), points },
      viz: buildViz({ mlp: m, points }),
      explanation:
        `**Training complete.** Final loss = ${finalLoss.toFixed(4)}, ` +
        `${finalCorrect}/${points.length} XOR corners classified correctly. ` +
        `Try a higher learning rate for faster convergence, or more epochs if it's still stuck.`,
    } satisfies AlgoSnapshot;
  },
};

function computeLoss(m: MLPState, points: XORPoint[]): number {
  let total = 0;
  for (const p of points) {
    const { oOut } = forward(p.x, p.y, m);
    const d = oOut - p.label;
    total += 0.5 * d * d;
  }
  return total / points.length;
}

export default mlp;
