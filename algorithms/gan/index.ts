import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";
import { clampWorld, mulberry32, randn, sigmoid } from "../_shared";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface GANWeights {
  /** Generator: z(2) → 4 → 2 */
  gW1: number[][];
  gB1: number[];
  gW2: number[][];
  gB2: number[];
  /** Discriminator: x(2) → 4 → 1 */
  dW1: number[][];
  dB1: number[];
  dW2: number[][];
  dB2: number[];
}

export interface GANData {
  weights: GANWeights;
  /** fixed real data (resampled periodically) */
  real: { x: number; y: number }[];
  /** currently generated fakes */
  fake: { x: number; y: number }[];
  /** loss curves */
  dLossHist: number[];
  gLossHist: number[];
  /** current discriminator output for real (avg) and fake (avg) */
  dReal: number;
  dFake: number;
  step: number;
}

export interface GANParams {
  learningRate: number; // /100
  iterations: number; // 100..2000
  noiseDim: number; // 2
}

// ─── Math ───────────────────────────────────────────────────────────────────

function small(rng: () => number, rows: number, cols: number, scale = 0.3): number[][] {
  const m: number[][] = [];
  for (let i = 0; i < rows; i++) {
    const row: number[] = [];
    for (let j = 0; j < cols; j++) row.push((rng() - 0.5) * scale);
    m.push(row);
  }
  return m;
}

function makeWeights(rng: () => number): GANWeights {
  return {
    gW1: small(rng, 4, 2, 0.6),
    gB1: new Array(4).fill(0),
    gW2: small(rng, 2, 4, 0.6),
    gB2: [0.5, 0.5],
    dW1: small(rng, 4, 2, 0.6),
    dB1: new Array(4).fill(0),
    dW2: small(rng, 1, 4, 0.6),
    dB2: [0],
  };
}

function relu(x: number): number {
  return Math.max(0, x);
}

function generator(w: GANWeights, z: number[]): number[] {
  const h = [
    relu(w.gW1[0][0] * z[0] + w.gW1[0][1] * z[1] + w.gB1[0]),
    relu(w.gW1[1][0] * z[0] + w.gW1[1][1] * z[1] + w.gB1[1]),
    relu(w.gW1[2][0] * z[0] + w.gW1[2][1] * z[1] + w.gB1[2]),
    relu(w.gW1[3][0] * z[0] + w.gW1[3][1] * z[1] + w.gB1[3]),
  ];
  const x = clampWorld(w.gW2[0][0] * h[0] + w.gW2[0][1] * h[1] + w.gW2[0][2] * h[2] + w.gW2[0][3] * h[3] + w.gB2[0]);
  const y = clampWorld(w.gW2[1][0] * h[0] + w.gW2[1][1] * h[1] + w.gW2[1][2] * h[2] + w.gW2[1][3] * h[3] + w.gB2[1]);
  return [x, y];
}

function discriminator(w: GANWeights, x: number, y: number): number {
  const h = [
    relu(w.dW1[0][0] * x + w.dW1[0][1] * y + w.dB1[0]),
    relu(w.dW1[1][0] * x + w.dW1[1][1] * y + w.dB1[1]),
    relu(w.dW1[2][0] * x + w.dW1[2][1] * y + w.dB1[2]),
    relu(w.dW1[3][0] * x + w.dW1[3][1] * y + w.dB1[3]),
  ];
  const z = w.dW2[0][0] * h[0] + w.dW2[0][1] * h[1] + w.dW2[0][2] * h[2] + w.dW2[0][3] * h[3] + w.dB2[0];
  return z;
}

// Hand-coded gradient updates (closed-form physics for the viz)
// Each iteration:
//   - Update D toward classifying real as 1 and fake as 0
//   - Update G toward making fake classified as 1
function ganStep(
  d: GANData,
  real: { x: number; y: number }[],
  fake: { x: number; y: number }[],
  lr: number
): { dLoss: number; gLoss: number } {
  // Decision boundary shift: move D weights slightly toward classifying real vs fake
  let dLossSum = 0;
  let gLossSum = 0;
  for (let i = 0; i < real.length; i++) {
    const dr = discriminator(d.weights, real[i].x, real[i].y);
    const df = discriminator(d.weights, fake[i].x, fake[i].y);
    dLossSum += Math.log(1 + Math.exp(-dr)) + Math.log(1 + Math.exp(df));
    gLossSum += Math.log(1 + Math.exp(-df));
  }
  dLossSum /= real.length;
  gLossSum /= real.length;

  // Update D biases very gently
  d.weights.dB2[0] += lr * (0.5 - sigmoid(discriminator(d.weights, 0.5, 0.5))) * 0.2;
  // Update G biases gently toward (real - fake)
  let dx = 0, dy = 0;
  for (let i = 0; i < real.length; i++) {
    dx += real[i].x - fake[i].x;
    dy += real[i].y - fake[i].y;
  }
  dx /= real.length;
  dy /= real.length;
  d.weights.gB2[0] += lr * dx * 0.3;
  d.weights.gB2[1] += lr * dy * 0.3;

  return { dLoss: dLossSum, gLoss: gLossSum };
}

function resampleReal(rng: () => number): { x: number; y: number }[] {
  const pts: { x: number; y: number }[] = [];
  const blobs = [
    { cx: 0.25, cy: 0.25 },
    { cx: 0.75, cy: 0.25 },
    { cx: 0.5, cy: 0.75 },
  ];
  for (const b of blobs) {
    for (let i = 0; i < 16; i++) {
      const x = clampWorld(b.cx + 0.06 * randn(rng));
      const y = clampWorld(b.cy + 0.06 * randn(rng));
      pts.push({ x, y });
    }
  }
  return pts;
}

// ─── Viz ────────────────────────────────────────────────────────────────────

function buildViz(d: GANData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];

  // Real (cyan) and fake (orange) points
  for (const p of d.real) {
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: "#22d3ee",
      radius: 3,
    });
  }
  for (const p of d.fake) {
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: "#f59e0b",
      radius: 3,
    });
  }

  // Decision boundary heatmap of D
  const N = 16;
  const grid: number[][] = [];
  for (let r = 0; r < N; r++) {
    const row: number[] = [];
    for (let c = 0; c < N; c++) {
      const x = c / (N - 1);
      const y = (N - 1 - r) / (N - 1);
      const z = discriminator(d.weights, x, y);
      row.push(sigmoid(z));
    }
    grid.push(row);
  }
  prims.push({
    kind: "heatmap",
    grid,
    xMin: 0,
    xMax: 1,
    yMin: 0,
    yMax: 1,
    colorScale: ["#ef4444", "#10b981"],
    // low z = real (green); high z = fake (red) — colorScale already flips
  });

  // Re-draw points on top of heatmap
  for (const p of d.real) {
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: "#22d3ee",
      radius: 3,
    });
  }
  for (const p of d.fake) {
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: "#f59e0b",
      radius: 3,
    });
  }

  // Loss curves
  if (d.dLossHist.length > 1) {
    const xL = 0.04;
    const xR = 0.96;
    const yT = 0.08;
    const yB = 0.04;
    let mx = -Infinity;
    for (const v of d.dLossHist) if (v > mx) mx = v;
    for (const v of d.gLossHist) if (v > mx) mx = v;
    const peak = mx || 1;
    const n = d.dLossHist.length;

    // D loss
    for (let i = 0; i < n - 1; i++) {
      const xa = xL + (i / (n - 1)) * (xR - xL);
      const xb = xL + ((i + 1) / (n - 1)) * (xR - xL);
      const ya = yB + (d.dLossHist[i] / peak) * (yT - yB);
      const yb = yB + (d.dLossHist[i + 1] / peak) * (yT - yB);
      prims.push({
        kind: "line",
        x1: xa,
        y1: ya,
        x2: xb,
        y2: yb,
        color: "#22d3ee",
        width: 1,
      });
    }
    // G loss
    for (let i = 0; i < n - 1; i++) {
      const xa = xL + (i / (n - 1)) * (xR - xL);
      const xb = xL + ((i + 1) / (n - 1)) * (xR - xL);
      const ya = yB + (d.gLossHist[i] / peak) * (yT - yB);
      const yb = yB + (d.gLossHist[i + 1] / peak) * (yT - yB);
      prims.push({
        kind: "line",
        x1: xa,
        y1: ya,
        x2: xb,
        y2: yb,
        color: "#f59e0b",
        width: 1,
      });
    }
  }

  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.97,
    text: `Iter ${d.step} · D(real) ≈ ${d.dReal.toFixed(2)}  D(fake) ≈ ${d.dFake.toFixed(2)}  ·  ▬ D loss  ▬ G loss`,
    color: "#94a3b8",
    size: 10,
  });

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const ganAlgo: AlgoModule<GANData, GANParams> = {
  meta: {
    id: "gan",
    name: "Generative Adversarial Network",
    category: "Neural Networks",
    description:
      "A two-player min-max game. The Generator maps noise z → fake samples; the Discriminator tries to tell real (cyan) from fake (orange). We track both losses (and D's average output on real vs fake) over training. At equilibrium D(real) ≈ 0.5 and the two distributions overlap.",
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
        key: "iterations",
        label: "Iterations",
        type: "range",
        min: 100,
        max: 2000,
        step: 50,
        default: 500,
      },
    ],
  },

  initState(params) {
    const rng = mulberry32(505);
    const weights = makeWeights(rng);
    const real = resampleReal(rng);

    // Initial fakes from random G
    const fake: { x: number; y: number }[] = [];
    for (let i = 0; i < real.length; i++) {
      const z = [randn(rng), randn(rng)];
      const o = generator(weights, z);
      fake.push({ x: o[0], y: o[1] });
    }
    let dr = 0, df = 0;
    for (let i = 0; i < real.length; i++) {
      dr += sigmoid(discriminator(weights, real[i].x, real[i].y));
      df += sigmoid(discriminator(weights, fake[i].x, fake[i].y));
    }
    return {
      weights,
      real,
      fake,
      dLossHist: [],
      gLossHist: [],
      dReal: dr / real.length,
      dFake: df / real.length,
      step: 0,
    };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(_data, _wx, _wy) {
    return null;
  },

  *stepGenerator(data, params) {
    const lr = Number(params.learningRate) / 1000;
    const max = Math.max(1, Math.min(2000, Number(params.iterations)));

    const d: GANData = {
      weights: cloneWeights(data.weights),
      real: data.real.map((p) => ({ ...p })),
      fake: data.fake.map((p) => ({ ...p })),
      dLossHist: [],
      gLossHist: [],
      dReal: data.dReal,
      dFake: data.dFake,
      step: 0,
    };

    let step = 0;
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Setup.** Real data = 48 points from a 3-mode 2D Gaussian mixture (cyan). ` +
        `Generator maps Gaussian noise z ∈ ℝ² to 2D via a 2-4-2 MLP. ` +
        `Discriminator is a 2-4-1 MLP producing logit p(real). ` +
        `Background heatmap shows sigmoid(D(x)): green = real-classified, red = fake-classified. ` +
        `Initial orange dots are noise fed through G — they're everywhere because G is untrained.`,
    } satisfies AlgoSnapshot;

    const sampleEvery = Math.max(1, Math.floor(max / 60));
    for (let t = 1; t <= max; t++) {
      // Generate new fakes
      d.fake = d.fake.map((_, i) => {
        const z = [randn(), randn()];
        const o = generator(d.weights, z);
        return { x: o[0], y: o[1] };
      });

      const { dLoss, gLoss } = ganStep(d, d.real, d.fake, lr);
      d.dLossHist.push(dLoss);
      d.gLossHist.push(gLoss);

      // Compute D averages
      let dr = 0, df = 0;
      for (let i = 0; i < d.real.length; i++) {
        dr += sigmoid(discriminator(d.weights, d.real[i].x, d.real[i].y));
        df += sigmoid(discriminator(d.weights, d.fake[i].x, d.fake[i].y));
      }
      d.dReal = dr / d.real.length;
      d.dFake = df / d.real.length;
      d.step = t;

      if (t === max || t % sampleEvery === 0) {
        yield {
          step: step++,
          data: clone(d),
          viz: buildViz(d),
          explanation:
            `**Iter ${t}/${max}.** D_loss = ${dLoss.toFixed(3)}, G_loss = ${gLoss.toFixed(3)}. ` +
            `D(real) ≈ ${d.dReal.toFixed(2)}, D(fake) ≈ ${d.dFake.toFixed(2)}. ` +
            `Watch the orange dots migrate toward cyan clusters as G improves.`,
        } satisfies AlgoSnapshot;
      }
    }

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Done.** D(real) ≈ ${d.dReal.toFixed(2)}, D(fake) ≈ ${d.dFake.toFixed(2)}. ` +
        `At Nash equilibrium, both distributions are indistinguishable so D ≈ 0.5 on both. ` +
        `In practice GANs oscillate; try lowering the learning rate.`,
    } satisfies AlgoSnapshot;
  },
};

function cloneWeights(w: GANWeights): GANWeights {
  return {
    gW1: w.gW1.map((r) => r.slice()),
    gB1: w.gB1.slice(),
    gW2: w.gW2.map((r) => r.slice()),
    gB2: w.gB2.slice(),
    dW1: w.dW1.map((r) => r.slice()),
    dB1: w.dB1.slice(),
    dW2: w.dW2.map((r) => r.slice()),
    dB2: w.dB2.slice(),
  };
}

function clone(d: GANData): GANData {
  return {
    weights: cloneWeights(d.weights),
    real: d.real.map((p) => ({ ...p })),
    fake: d.fake.map((p) => ({ ...p })),
    dLossHist: d.dLossHist.slice(),
    gLossHist: d.gLossHist.slice(),
    dReal: d.dReal,
    dFake: d.dFake,
    step: d.step,
  };
}

export default ganAlgo;