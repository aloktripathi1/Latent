import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";
import { clampWorld, mulberry32, sigmoid } from "../_shared";

// ─── Types ──────────────────────────────────────────────────────────────────

/**
 * Tiny LSTM cell with H=1 hidden unit so we can show all four gates
 * (forget / input / output / candidate) as scalar activations over time.
 */
export interface LSTMWeights {
  /** concatenated [h_prev, x] → gate pre-activations, shape (4H × (H+1)) */
  Wf: number[]; // forget gate
  Wi: number[]; // input gate
  Wc: number[]; // candidate
  Wo: number[]; // output gate
  bf: number;
  bi: number;
  bc: number;
  bo: number;
}

export interface LSTMStep {
  t: number;
  x: number;
  hPrev: number;
  cPrev: number;
  f: number;
  i: number;
  cTilde: number;
  o: number;
  c: number;
  h: number;
}

export interface LSTMState {
  weights: LSTMWeights;
  input: number[];
  steps: LSTMStep[];
  currentT: number;
  hFinal: number;
  cFinal: number;
}

export interface LSTMParams {
  /** 0..100, bias on forget gate (Hochreiter's "large initial bias") */
  forgetBias: number;
  inputScale: number;
}

// ─── Init weights ────────────────────────────────────────────────────────────

function makeWeights(rng: () => number, fb: number): LSTMWeights {
  return {
    Wf: [(rng() - 0.5) * 1.5, (rng() - 0.5) * 1.5],
    Wi: [(rng() - 0.5) * 1.5, (rng() - 0.5) * 1.5],
    Wc: [(rng() - 0.5) * 1.5, (rng() - 0.5) * 1.5],
    Wo: [(rng() - 0.5) * 1.5, (rng() - 0.5) * 1.5],
    bf: fb,
    bi: 0,
    bc: 0,
    bo: 0,
  };
}

function lstmCell(W: LSTMWeights, x: number, hPrev: number, cPrev: number) {
  const f = sigmoid(W.Wf[0] * x + W.Wf[1] * hPrev + W.bf);
  const i = sigmoid(W.Wi[0] * x + W.Wi[1] * hPrev + W.bi);
  const cTilde = Math.tanh(W.Wc[0] * x + W.Wc[1] * hPrev + W.bc);
  const o = sigmoid(W.Wo[0] * x + W.Wo[1] * hPrev + W.bo);
  const c = f * cPrev + i * cTilde;
  const h = o * Math.tanh(c);
  return { f, i, cTilde, o, c, h };
}

// ─── Viz ────────────────────────────────────────────────────────────────────

const FORGET_COLOR = "#ef4444";
const INPUT_COLOR = "#22d3ee";
const CAND_COLOR = "#a3e635";
const OUT_COLOR = "#f59e0b";

function drawGateTrace(
  prims: VizPrimitive[],
  values: number[],
  t: number,
  color: string,
  label: string,
  yT: number,
  yB: number,
  xL: number,
  xR: number
) {
  // Vertical bar at each t
  for (let i = 0; i < values.length; i++) {
    const x = xL + (i / Math.max(1, values.length - 1)) * (xR - xL);
    const v = clampWorld(values[i]);
    prims.push({
      kind: "region",
      points: [
        { x: x - 0.008, y: yB },
        { x: x + 0.008, y: yB },
        { x: x + 0.008, y: yB - v * (yB - yT) },
        { x: x - 0.008, y: yB - v * (yB - yT) },
      ],
      color,
      opacity: 0.7,
    });
  }
  // Connecting line (scaled to fit)
  for (let i = 0; i < values.length - 1; i++) {
    const x1 = xL + (i / Math.max(1, values.length - 1)) * (xR - xL);
    const x2 = xL + ((i + 1) / Math.max(1, values.length - 1)) * (xR - xL);
    const y1 = yB - values[i] * (yB - yT);
    const y2 = yB - values[i + 1] * (yB - yT);
    prims.push({
      kind: "line",
      x1,
      y1,
      x2,
      y2,
      color,
      width: 1.0,
    });
  }
  prims.push({
    kind: "text",
    x: xL - 0.04,
    y: (yT + yB) / 2,
    text: label,
    color,
    size: 8,
    anchor: "end" as CanvasTextAlign,
  });
  // Cursor
  if (t >= 0 && t < values.length) {
    const x = xL + (t / Math.max(1, values.length - 1)) * (xR - xL);
    prims.push({
      kind: "line",
      x1: x,
      y1: yT - 0.005,
      x2: x,
      y2: yB + 0.005,
      color: "#ffffff",
      width: 0.6,
      dashed: true,
    });
  }
}

function buildViz(data: LSTMState): VizPrimitive[] {
  const prims: VizPrimitive[] = [];
  const { input, steps, currentT } = data;
  const T = input.length;
  const xL = 0.18;
  const xR = 0.96;

  // Input row
  for (let i = 0; i < T; i++) {
    const x = xL + (i / Math.max(1, T - 1)) * (xR - xL);
    const v = clampWorld(input[i]);
    prims.push({
      kind: "region",
      points: [
        { x: x - 0.008, y: 0.96 },
        { x: x + 0.008, y: 0.96 },
        { x: x + 0.008, y: 0.96 - v * 0.06 },
        { x: x - 0.008, y: 0.96 - v * 0.06 },
      ],
      color: "#94a3b8",
      opacity: 0.7,
    });
  }
  prims.push({
    kind: "text",
    x: xL - 0.04,
    y: 0.93,
    text: "x_t",
    color: "#94a3b8",
    size: 8,
    anchor: "end",
  });

  // 4 gate traces
  drawGateTrace(prims, steps.map((s) => s.f), currentT, FORGET_COLOR, "f_t (forget)", 0.78, 0.86, xL, xR);
  drawGateTrace(prims, steps.map((s) => s.i), currentT, INPUT_COLOR, "i_t (input)", 0.62, 0.70, xL, xR);
  drawGateTrace(prims, steps.map((s) => s.cTilde), currentT, CAND_COLOR, "c̃_t (candidate)", 0.46, 0.54, xL, xR);
  drawGateTrace(prims, steps.map((s) => s.o), currentT, OUT_COLOR, "o_t (output)", 0.30, 0.38, xL, xR);

  // Cell state c_t and hidden h_t — drawn as line plots that aren't gate-shaped (signed)
  const drawSigned = (
    values: number[],
    color: string,
    label: string,
    yMid: number,
    yScale: number
  ) => {
    for (let i = 0; i < values.length - 1; i++) {
      const x1 = xL + (i / Math.max(1, values.length - 1)) * (xR - xL);
      const x2 = xL + ((i + 1) / Math.max(1, values.length - 1)) * (xR - xL);
      const y1 = yMid - values[i] * yScale;
      const y2 = yMid - values[i + 1] * yScale;
      prims.push({
        kind: "line",
        x1,
        y1,
        x2,
        y2,
        color,
        width: 1.5,
      });
    }
    for (let i = 0; i < values.length; i++) {
      const x = xL + (i / Math.max(1, values.length - 1)) * (xR - xL);
      prims.push({
        kind: "point",
        x,
        y: yMid - values[i] * yScale,
        color,
        radius: 2.5,
      });
    }
    prims.push({
      kind: "line",
      x1: xL,
      y1: yMid,
      x2: xR,
      y2: yMid,
      color: "#1e293b",
      width: 1,
      dashed: true,
    });
    prims.push({
      kind: "text",
      x: xL - 0.04,
      y: yMid + 0.01,
      text: label,
      color,
      size: 8,
      anchor: "end",
    });
  };

  drawSigned(steps.map((s) => s.c), "#e2e8f0", "c_t", 0.18, 0.07);
  drawSigned(steps.map((s) => s.h), "#fbbf24", "h_t", 0.10, 0.07);

  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.04,
    text: `LSTM · step ${currentT}/${T - 1} · c_t = f_t·c_{t-1} + i_t·c̃_t; h_t = o_t·tanh(c_t)`,
    color: "#cbd5e1",
    size: 10,
  });

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const lstmAlgo: AlgoModule<LSTMState, LSTMParams> = {
  meta: {
    id: "lstm",
    name: "Long Short-Term Memory",
    category: "Neural Networks",
    description:
      "An LSTM cell uses gated write/read/forget operations to control information flow through time, mitigating vanishing gradients. We track four scalar gates per step (forget, input, candidate, output), the cell state c_t, and the hidden state h_t — all over a 16-step unrolled sequence.",
    params: [
      {
        key: "forgetBias",
        label: "Forget-gate bias",
        type: "range",
        min: 0,
        max: 100,
        step: 5,
        default: 50,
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
    const fb = Number(params.forgetBias) / 50 - 1; // map 0..100 → -1..+1
    const rng = mulberry32(202);
    const weights = makeWeights(rng, fb);

    const T = 16;
    const input: number[] = [];
    for (let i = 0; i < T; i++) {
      const v = 0.5 + 0.4 * Math.sin(i * 0.7) + 0.1 * Math.sin(i * 1.9);
      input.push(clampWorld(0.5 + v * Number(params.inputScale) / 100));
    }
    const steps: LSTMStep[] = [];
    let h = 0;
    let c = 0;
    for (let t = 0; t < T; t++) {
      const r = lstmCell(weights, input[t], h, c);
      steps.push({
        t,
        x: input[t],
        hPrev: h,
        cPrev: c,
        f: r.f,
        i: r.i,
        cTilde: r.cTilde,
        o: r.o,
        c: r.c,
        h: r.h,
      });
      h = r.h;
      c = r.c;
    }
    return {
      weights,
      input,
      steps,
      currentT: -1,
      hFinal: h,
      cFinal: c,
    };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(_data, _wx, _wy) {
    return null;
  },

  *stepGenerator(data, params) {
    const d: LSTMState = {
      weights: data.weights,
      input: data.input.slice(),
      steps: data.steps.map((s) => ({ ...s })),
      currentT: -1,
      hFinal: data.hFinal,
      cFinal: data.cFinal,
    };
    const T = d.input.length;

    let step = 0;
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Setup.** 16-step unrolled LSTM with random weights. Forget-gate bias = ${data.weights.bf.toFixed(2)} ` +
        `(Hochreiter's trick: initialize positive so the default behavior is "remember everything"). ` +
        `Top-down: input x_t, then four gates f/i/c̃/o, then cell state c_t and hidden h_t.`,
    } satisfies AlgoSnapshot;

    for (let t = 0; t < T; t++) {
      d.currentT = t;
      yield {
        step: step++,
        data: clone(d),
        viz: buildViz(d),
        explanation:
          `**t=${t}.** x_t=${d.input[t].toFixed(2)}. ` +
          `f=${d.steps[t].f.toFixed(2)}, i=${d.steps[t].i.toFixed(2)}, ` +
          `c̃=${d.steps[t].cTilde.toFixed(2)}, o=${d.steps[t].o.toFixed(2)}. ` +
          `c_t=${d.steps[t].c.toFixed(2)}, h_t=${d.steps[t].h.toFixed(2)}.`,
      } satisfies AlgoSnapshot;
    }

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Done.** Final h_T=${d.hFinal.toFixed(2)}, c_T=${d.cFinal.toFixed(2)}. ` +
        `Try raising the forget-gate bias to see c_t become more stable, or lowering it to see the cell "leak".`,
    } satisfies AlgoSnapshot;
  },
};

function clone(d: LSTMState): LSTMState {
  return {
    weights: d.weights,
    input: d.input.slice(),
    steps: d.steps.map((s) => ({ ...s })),
    currentT: d.currentT,
    hFinal: d.hFinal,
    cFinal: d.cFinal,
  };
}

export default lstmAlgo;
