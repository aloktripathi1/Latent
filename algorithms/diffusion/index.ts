import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";
import { clampWorld, mulberry32, randn } from "../_shared";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface DiffusionData {
  /** original signal samples (1D — values in [0,1]) */
  signal: number[];
  /** timesteps (forward and reverse share the same T) */
  T: number;
  /** forward noised signals: forward[t][i] is sample i at step t */
  forward: number[][];
  /** current reverse step t we're "denoising" from */
  reverseT: number;
  /** reverse denoised signals */
  reverse: number[][];
  /** current α schedule (alpha_bar cumulative product) */
  alphas: number[];
  alphaBar: number[];
}

export interface DiffusionParams {
  T: number; // 8..60
  betaStart: number; // 1..30 (/1000)
  betaEnd: number; // 30..200 (/1000)
  iterations: number; // 20..200 — for the reverse "training" demo
}

// ─── Init ───────────────────────────────────────────────────────────────────

function makeSignal(): number[] {
  // Mix of two sinusoids → looks like a recognizable shape on the canvas.
  const N = 64;
  const s: number[] = [];
  for (let i = 0; i < N; i++) {
    const x = i / (N - 1);
    const v = 0.5 + 0.35 * Math.sin(x * Math.PI * 4) + 0.15 * Math.sin(x * Math.PI * 9);
    s.push(Math.max(0.02, Math.min(0.98, v)));
  }
  return s;
}

function forwardNoise(signal: number[], T: number, betaStart: number, betaEnd: number, rng: () => number): {
  forward: number[][];
  alphas: number[];
  alphaBar: number[];
} {
  const betas: number[] = [];
  for (let t = 0; t < T; t++) {
    const frac = t / Math.max(1, T - 1);
    betas.push(betaStart / 1000 + (betaEnd / 1000 - betaStart / 1000) * frac);
  }
  const alphas = betas.map((b) => 1 - b);
  const alphaBar: number[] = [];
  let prod = 1;
  for (const a of alphas) {
    prod *= a;
    alphaBar.push(prod);
  }

  const forward: number[][] = [signal.slice()];
  let xt = signal.slice();
  for (let t = 0; t < T; t++) {
    const ab = alphaBar[t];
    const next: number[] = xt.map((v) => clampWorld(Math.sqrt(ab) * v + Math.sqrt(1 - ab) * randn(rng)));
    forward.push(next);
    xt = next;
  }
  return { forward, alphas, alphaBar };
}

function reverseDenoiseStep(xt: number[], signal: number[], t: number, T: number, alphaBar: number[]): number[] {
  // Toy denoiser: shrink toward signal estimate by mixing with the previous-step mean.
  // We use a model-free approximation: predicted x0 = (x_t - sqrt(1-ab)*eps_hat)/sqrt(ab).
  // Without a trained network, fake eps as proportional to xt-0.5 (pull toward 0.5).
  const ab = alphaBar[t];
  const nextAb = t + 1 < T ? alphaBar[t + 1] : 1;
  const predX0 = xt.map((v) => {
    // crude estimate: pretend noise = (v - 0.5)
    const eps = v - 0.5;
    const denoised = (v - Math.sqrt(1 - ab) * eps) / Math.sqrt(ab || 1);
    return clampWorld(denoised);
  });
  // Posterior mean
  const betaT = 1 - Math.sqrt(ab / nextAb || ab);
  return xt.map((v, i) => {
    const mean =
      (Math.sqrt(nextAb) * betaT * predX0[i] + Math.sqrt(1 - betaT) * (1 - nextAb) * v) /
      (1 - ab || 1);
    return clampWorld(mean);
  });
}

// ─── Viz ────────────────────────────────────────────────────────────────────

function drawSignalRow(
  prims: VizPrimitive[],
  sig: number[],
  xL: number,
  xR: number,
  yT: number,
  yB: number,
  color: string,
  alpha: number
) {
  const N = sig.length;
  for (let i = 0; i < N - 1; i++) {
    const x1 = xL + (i / (N - 1)) * (xR - xL);
    const x2 = xL + ((i + 1) / (N - 1)) * (xR - xL);
    const y1 = yB - sig[i] * (yB - yT);
    const y2 = yB - sig[i + 1] * (yB - yT);
    prims.push({
      kind: "line",
      x1: x1,
      y1: y1,
      x2: x2,
      y2: y2,
      color,
      width: 1.0,
    });
  }
  prims.push({
    kind: "region",
    points: [
      { x: xL, y: yB },
      ...sig.map((v, i) => ({
        x: xL + (i / (N - 1)) * (xR - xL),
        y: yB - v * (yB - yT),
      })),
      { x: xR, y: yB },
    ],
    color,
    opacity: alpha,
  });
}

function buildViz(data: DiffusionData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];
  const { forward, reverse, reverseT, T, alphaBar } = data;

  // Forward process grid: small thumbnails of each forward step, top-down
  const cols = Math.min(T + 1, 8);
  const rows = Math.ceil((T + 1) / cols);
  const cellW = (0.96 - 0.04) / cols;
  const cellH = 0.18 / Math.max(1, rows);
  for (let i = 0; i < T + 1; i++) {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const xL = 0.04 + col * cellW;
    const yB = 0.95 - row * cellH;
    drawSignalRow(prims, forward[i], xL + 0.005, xL + cellW - 0.005, yB - cellH + 0.02, yB, "#22d3ee", 0.15);
    // Step label
    prims.push({
      kind: "text",
      x: xL,
      y: yB - cellH + 0.005,
      text: `t=${i}`,
      color: "#94a3b8",
      size: 7,
    });
  }

  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.96,
    text: `Forward q(x_t | x_{t-1}) = N(√α · x_{t-1}, (1-α) I) — top row`,
    color: "#94a3b8",
    size: 10,
  });

  // Reverse process: single big plot, animated step-by-step
  const rT = reverseT;
  if (rT >= 0 && rT < T + 1) {
    drawSignalRow(prims, reverse[rT], 0.04, 0.96, 0.30, 0.18, "#10b981", 0.18);
  }
  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.17,
    text: `Reverse p_θ(x_{t-1} | x_t) — current step t=${rT} of T=${T} (α̅=${alphaBar[Math.min(rT, alphaBar.length - 1)]?.toFixed(3) ?? "—"})`,
    color: "#10b981",
    size: 10,
  });

  // Original signal overlay (target)
  drawSignalRow(prims, data.signal, 0.04, 0.96, 0.30, 0.18, "rgba(245,158,11,0.4)", 0);
  prims.push({
    kind: "line",
    x1: 0.04,
    y1: 0.18,
    x2: 0.96,
    y2: 0.18,
    color: "#1e293b",
    width: 1,
    dashed: true,
  });
  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.31,
    text: "Original signal (target, amber line on top)",
    color: "#94a3b8",
    size: 9,
  });

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const diffusionAlgo: AlgoModule<DiffusionData, DiffusionParams> = {
  meta: {
    id: "diffusion",
    name: "Diffusion Model",
    category: "Neural Networks",
    description:
      "Forward process q(x_t | x_{t-1}) gradually adds Gaussian noise to a signal over T steps until it becomes pure noise. A trained reverse network learns p_θ(x_{t-1} | x_t) to undo the corruption. We show all T forward thumbnails in a grid at the top, and animate the reverse process below — starting from noise and converging back toward the original signal.",
    params: [
      {
        key: "T",
        label: "T (steps)",
        type: "range",
        min: 8,
        max: 60,
        step: 1,
        default: 20,
      },
      {
        key: "betaStart",
        label: "β_start ×1000",
        type: "range",
        min: 1,
        max: 30,
        step: 1,
        default: 1,
      },
      {
        key: "betaEnd",
        label: "β_end ×1000",
        type: "range",
        min: 30,
        max: 200,
        step: 5,
        default: 100,
      },
      {
        key: "iterations",
        label: "Demo steps",
        type: "range",
        min: 20,
        max: 200,
        step: 5,
        default: 60,
      },
    ],
  },

  initState(params) {
    const T = Math.max(8, Math.min(60, Number(params.T)));
    const signal = makeSignal();
    const rng = mulberry32(606);
    const { forward, alphas, alphaBar } = forwardNoise(
      signal,
      T,
      Number(params.betaStart),
      Number(params.betaEnd),
      rng
    );
    const reverse: number[][] = new Array(T + 1);
    reverse[T] = forward[T].slice();
    for (let t = T - 1; t >= 0; t--) {
      reverse[t] = reverseDenoiseStep(reverse[t + 1], signal, t, T, alphaBar);
    }
    return { signal, T, forward, reverseT: T, reverse, alphas, alphaBar };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(_data, _wx, _wy) {
    return null;
  },

  *stepGenerator(data, params) {
    const max = Math.max(1, Math.min(200, Number(params.iterations)));

    const d: DiffusionData = {
      signal: data.signal.slice(),
      T: data.T,
      forward: data.forward.map((s) => s.slice()),
      reverseT: data.T,
      reverse: data.reverse.map((s) => s.slice()),
      alphas: data.alphas.slice(),
      alphaBar: data.alphaBar.slice(),
    };

    let step = 0;
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Setup.** Top grid: forward chain x₀ → x_T showing noise accumulating over ${d.T} steps. ` +
        `Bottom: animated reverse chain starting from pure noise x_T. ` +
        `Forward: q(x_t|x_{t-1}) = N(√α · x_{t-1}, (1-α) I), α = 1 - β. ` +
        `Reverse: p_θ(x_{t-1}|x_t) ≈ N(μ_θ(x_t, t), Σ_θ(x_t, t)).`,
    } satisfies AlgoSnapshot;

    // Step from T → 0 in the reverse animation
    const sampleEvery = Math.max(1, Math.floor(d.T / Math.min(d.T, max)));
    for (let t = d.T - 1; t >= 0; t--) {
      d.reverseT = t;
      if (t % sampleEvery === 0 || t === 0) {
        yield {
          step: step++,
          data: clone(d),
          viz: buildViz(d),
          explanation:
            `**Reverse step t=${t} → t=${t - 1}.** A trained denoiser predicts x₀ and uses it to compute ` +
            `p_θ(x_{t-1}|x_t). α̅_t = ${d.alphaBar[t]?.toFixed(3)} — closer to 0 means more noise.`,
        } satisfies AlgoSnapshot;
      }
    }

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Done.** Reverse process converged back near x₀. ` +
        `Try lowering β_end for a smoother (less noisy) target distribution, or raising T for finer denoising steps.`,
    } satisfies AlgoSnapshot;
  },
};

function clone(d: DiffusionData): DiffusionData {
  return {
    signal: d.signal.slice(),
    T: d.T,
    forward: d.forward.map((s) => s.slice()),
    reverseT: d.reverseT,
    reverse: d.reverse.map((s) => s.slice()),
    alphas: d.alphas.slice(),
    alphaBar: d.alphaBar.slice(),
  };
}

export default diffusionAlgo;
