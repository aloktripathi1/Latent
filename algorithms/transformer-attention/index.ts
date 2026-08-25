import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";
import { clampWorld, mulberry32 } from "../_shared";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface AttentionToken {
  x: number;
  y: number;
  label: string;
}

export interface AttentionData {
  /** token positions in 2D */
  tokens: AttentionToken[];
  /** Q, K, V vectors (each token × dim) */
  Q: number[][];
  K: number[][];
  V: number[][];
  /** softmax attention weights */
  A: number[][];
  /** self-attention output per token (linear combination of V) */
  output: number[][];
  /** current step (0..phases) */
  phase: number;
}

export interface AttentionParams {
  numHeads: number;
  temperature: number; // 5..30, divided by 10 — controls softmax sharpness
}

// ─── Helpers ────────────────────────────────────────────────────────────────

function matMul(a: number[][], b: number[][]): number[][] {
  const r = a.length;
  const m = b[0].length;
  const k = b.length;
  const out: number[][] = Array.from({ length: r }, () => new Array(m).fill(0));
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let p = 0; p < k; p++) s += a[i][p] * b[p][j];
      out[i][j] = s;
    }
  }
  return out;
}

function transpose(m: number[][]): number[][] {
  const r = m.length;
  const c = m[0].length;
  const out: number[][] = Array.from({ length: c }, () => new Array(r).fill(0));
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < c; j++) out[j][i] = m[i][j];
  }
  return out;
}

function rowSoftmax(M: number[][]): number[][] {
  return M.map((row) => {
    const mx = Math.max(...row);
    const exps = row.map((v) => Math.exp(v - mx));
    const sum = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map((e) => e / sum);
  });
}

// ─── Viz ────────────────────────────────────────────────────────────────────

function buildViz(data: AttentionData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];
  const { tokens, A, phase } = data;
  const T = tokens.length;

  // Token row at bottom
  const tokenY = 0.12;
  const xs: number[] = [];
  for (let i = 0; i < T; i++) {
    const x = 0.10 + (i / (T - 1)) * 0.80;
    xs.push(x);
    prims.push({
      kind: "point",
      x,
      y: tokenY,
      color: "#22d3ee",
      radius: 8,
    });
    prims.push({
      kind: "text",
      x,
      y: tokenY - 0.05,
      text: tokens[i].label,
      color: "#cbd5e1",
      size: 10,
      anchor: "center" as CanvasTextAlign,
    });
  }

  // Attention-weighted edges between tokens (above token row)
  const edgeY0 = tokenY + 0.04;
  const edgeY1 = 0.65;
  for (let i = 0; i < T; i++) {
    for (let j = 0; j < T; j++) {
      if (i === j) continue;
      const w = A[i][j]; // row i = query
      // Curve via midpoint at top
      const cx = (xs[i] + xs[j]) / 2;
      const cy = edgeY1 + 0.10;
      // Bezier control: pull upward
      const x1 = xs[i];
      const y1 = edgeY0;
      const x2 = xs[j];
      const y2 = edgeY0;
      // Approximate a curve with two line segments
      prims.push({
        kind: "line",
        x1: x1,
        y1,
        x2: cx,
        y2: cy,
        color: i === tokens.length - 1 || phase >= 3 ? `rgba(245,158,11,${Math.max(0.1, w)})` : `rgba(148,163,184,${Math.max(0.05, w * 0.4)})`,
        width: 1 + 6 * w,
      });
      prims.push({
        kind: "line",
        x1: cx,
        y1: cy,
        x2: x2,
        y2,
        color: i === tokens.length - 1 || phase >= 3 ? `rgba(245,158,11,${Math.max(0.1, w)})` : `rgba(148,163,184,${Math.max(0.05, w * 0.4)})`,
        width: 1 + 6 * w,
      });
    }
  }

  // Attention matrix heatmap (top-right)
  const hx0 = 0.74;
  const hy0 = 0.78;
  const hs = 0.20;
  prims.push({
    kind: "heatmap",
    grid: A,
    xMin: hx0,
    xMax: hx0 + hs,
    yMin: hy0 - hs,
    yMax: hy0,
    colorScale: ["#0f172a", "#f59e0b"],
  });
  prims.push({
    kind: "text",
    x: hx0 + hs / 2,
    y: hy0 + 0.04,
    text: "Attention A",
    color: "#94a3b8",
    size: 9,
    anchor: "center" as CanvasTextAlign,
  });

  // Last-token query row (highlight in attention matrix)
  // (visual only — drawing annotations on top of heatmap)

  // Phase legend
  const phaseLabels = [
    "Tokens x_i",
    "Q = x W_Q, K = x W_K, V = x W_V",
    "S = Q·Kᵀ / √d",
    "A = softmax(S)",
    "output = A · V",
  ];
  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.04,
    text: `Phase ${phase}/4 — ${phaseLabels[phase] ?? ""}`,
    color: "#cbd5e1",
    size: 10,
  });

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const transformer: AlgoModule<AttentionData, AttentionParams> = {
  meta: {
    id: "transformer-attention",
    name: "Self-Attention (Transformer)",
    category: "Neural Networks",
    description:
      "Scaled dot-product self-attention. Each token projects to Q, K, V; the attention matrix A = softmax(Q·Kᵀ/√d) is shown as both a heatmap and as weighted edges drawn between tokens. output = A · V weights values by their attention scores.",
    params: [
      {
        key: "numHeads",
        label: "Heads",
        type: "range",
        min: 1,
        max: 4,
        step: 1,
        default: 1,
      },
      {
        key: "temperature",
        label: "Temperature ×10",
        type: "range",
        min: 5,
        max: 30,
        step: 1,
        default: 10,
      },
    ],
  },

  initState(_params) {
    const tokens: AttentionToken[] = [
      { x: 0.15, y: 0.6, label: "The" },
      { x: 0.4, y: 0.7, label: "cat" },
      { x: 0.55, y: 0.3, label: "sat" },
      { x: 0.7, y: 0.5, label: "on" },
      { x: 0.85, y: 0.65, label: "mat" },
    ];

    const rng = mulberry32(303);
    const dim = 2;
    const WQ = Array.from({ length: dim }, () => Array.from({ length: dim }, () => (rng() - 0.5) * 1.5));
    const WK = Array.from({ length: dim }, () => Array.from({ length: dim }, () => (rng() - 0.5) * 1.5));
    const WV = Array.from({ length: dim }, () => Array.from({ length: dim }, () => (rng() - 0.5) * 1.5));

    const X = tokens.map((t) => [t.x, t.y]);
    const Q = matMul(X, WQ);
    const K = matMul(X, WK);
    const V = matMul(X, WV);
    const S = matMul(Q, transpose(K)).map((r) => r.map((v) => v / Math.sqrt(dim)));
    const A = rowSoftmax(S);
    const output = matMul(A, V);

    return { tokens, Q, K, V, A, output, phase: 0 };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(_data, _wx, _wy) {
    return null;
  },

  *stepGenerator(data, params) {
    const d: AttentionData = {
      tokens: data.tokens.map((t) => ({ ...t })),
      Q: data.Q.map((r) => r.slice()),
      K: data.K.map((r) => r.slice()),
      V: data.V.map((r) => r.slice()),
      A: data.A.map((r) => r.slice()),
      output: data.output.map((r) => r.slice()),
      phase: 0,
    };

    const dim = 2;
    // Recompute with temperature adjustment for showing sharpness
    const temp = Math.max(0.5, Number(params.temperature) / 10);
    const rng = mulberry32(303);
    const WQ = Array.from({ length: dim }, () => Array.from({ length: dim }, () => (rng() - 0.5) * 1.5));
    const WK = Array.from({ length: dim }, () => Array.from({ length: dim }, () => (rng() - 0.5) * 1.5));
    const WV = Array.from({ length: dim }, () => Array.from({ length: dim }, () => (rng() - 0.5) * 1.5));
    const X = d.tokens.map((t) => [t.x, t.y]);
    const Q = matMul(X, WQ);
    const K = matMul(X, WK);
    const V = matMul(X, WV);
    const S = matMul(Q, transpose(K)).map((r) => r.map((v) => (v / Math.sqrt(dim)) * temp));
    const A = rowSoftmax(S);
    const output = matMul(A, V);
    d.Q = Q;
    d.K = K;
    d.V = V;
    d.A = A;
    d.output = output;

    let step = 0;
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz({ ...d, phase: 0 }),
      explanation:
        `**Step 1: tokens.** We have 5 token embeddings in 2D — visualized as the cyan dots at the bottom (named so the story is concrete). ` +
        `Now we'll project each token to three roles: Query (what am I looking for?), Key (what do I contain?), Value (what do I emit when attended to?).`,
    } satisfies AlgoSnapshot;

    for (let p = 1; p <= 4; p++) {
      d.phase = p;
      yield {
        step: step++,
        data: clone(d),
        viz: buildViz({ ...d, phase: p }),
        explanation:
          p === 1
            ? `**Step 2: project.** Q = X·W_Q, K = X·W_K, V = X·W_V. Each token now has three 2D vectors.`
            : p === 2
              ? `**Step 3: scores.** S = Q·Kᵀ / √d, scaled by temperature ${temp.toFixed(1)}. ` +
                `Each (query, key) pair gets a compatibility score — high when they point in similar directions.`
              : p === 3
                ? `**Step 4: softmax.** A = softmax(S row-wise). Each query row sums to 1; the heatmap upper-right shows this matrix; the curves above the tokens are weighted by row i's attention to all positions.`
                : `**Step 5: output.** output = A·V. Each token becomes a weighted mix of all values, weighted by its attention distribution. Edges in the graph above show how much each output pulls from each position.`,
      } satisfies AlgoSnapshot;
    }

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz({ ...d, phase: 4 }),
      explanation:
        `**Done.** Self-attention transformed X into output with one matrix multiply (× softmax). ` +
        `Multi-head attention runs ${Number(params.numHeads)} independent versions in parallel and concatenates. ` +
        `Try raising temperature to soften the distribution, or lowering to make it sparser.`,
    } satisfies AlgoSnapshot;
  },
};

function clone(d: AttentionData): AttentionData {
  return {
    tokens: d.tokens.map((t) => ({ ...t })),
    Q: d.Q.map((r) => r.slice()),
    K: d.K.map((r) => r.slice()),
    V: d.V.map((r) => r.slice()),
    A: d.A.map((r) => r.slice()),
    output: d.output.map((r) => r.slice()),
    phase: d.phase,
  };
}

export default transformer;