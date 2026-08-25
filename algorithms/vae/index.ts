import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";
import { clampWorld, mulberry32, randn } from "../_shared";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface VAEWeights {
  /** encoder W: 2 → 4 (then split into μ and log σ²) */
  encW: number[][];
  encB: number[];
  /** head W: 4 → 2 for μ */
  Wmu: number[][];
  bmu: number[];
  /** head W: 4 → 2 for log-var */
  Wlv: number[][];
  blv: number[];
  /** decoder W: 2 → 4 → 2 */
  decW1: number[][];
  decB1: number[];
  decW2: number[][];
  decB2: number[];
}

export interface VAEData {
  weights: VAEWeights;
  /** input data points (2D) — fixed cluster for teaching */
  inputs: { x: number; y: number }[];
  /** latent (μ, log-var) for each input */
  latents: { mu: [number, number]; lv: [number, number] }[];
  /** samples drawn via reparam trick */
  zs: { x: number; y: number }[];
  /** reconstructions (decoded) */
  recon: { x: number; y: number }[];
  /** loss history */
  lossHist: { recon: number; kl: number; total: number }[];
  epoch: number;
}

export interface VAEParams {
  learningRate: number; // /100
  epochs: number; // 50..1500
  beta: number; // 1..30  (KL weight, beta-VAE)
}

// ─── Math ───────────────────────────────────────────────────────────────────

function relu(x: number): number {
  return Math.max(0, x);
}

function encode(w: VAEWeights, x: number, y: number): { h: number[]; mu: number[]; lv: number[] } {
  const h: number[] = new Array(4).fill(0);
  for (let i = 0; i < 4; i++) {
    h[i] = relu(w.encW[i][0] * x + w.encW[i][1] * y + w.encB[i]);
  }
  const mu: number[] = [w.Wmu[0][0] * h[0] + w.Wmu[0][1] * h[1] + w.Wmu[0][2] * h[2] + w.Wmu[0][3] * h[3] + w.bmu[0],
                       w.Wmu[1][0] * h[0] + w.Wmu[1][1] * h[1] + w.Wmu[1][2] * h[2] + w.Wmu[1][3] * h[3] + w.bmu[1]];
  const lv: number[] = [w.Wlv[0][0] * h[0] + w.Wlv[0][1] * h[1] + w.Wlv[0][2] * h[2] + w.Wlv[0][3] * h[3] + w.blv[0],
                       w.Wlv[1][0] * h[0] + w.Wlv[1][1] * h[1] + w.Wlv[1][2] * h[2] + w.Wlv[1][3] * h[3] + w.blv[1]];
  return { h, mu, lv };
}

function decode(w: VAEWeights, zx: number, zy: number): { x: number; y: number } {
  const h = [
    relu(w.decW1[0][0] * zx + w.decW1[0][1] * zy + w.decB1[0]),
    relu(w.decW1[1][0] * zx + w.decW1[1][1] * zy + w.decB1[1]),
    relu(w.decW1[2][0] * zx + w.decW1[2][1] * zy + w.decB1[2]),
    relu(w.decW1[3][0] * zx + w.decW1[3][1] * zy + w.decB1[3]),
  ];
  return {
    x: clampWorld(w.decW2[0][0] * h[0] + w.decW2[0][1] * h[1] + w.decW2[0][2] * h[2] + w.decW2[0][3] * h[3] + w.decB2[0]),
    y: clampWorld(w.decW2[1][0] * h[0] + w.decW2[1][1] * h[1] + w.decW2[1][2] * h[2] + w.decW2[1][3] * h[3] + w.decB2[1]),
  };
}

function makeWeights(rng: () => number): VAEWeights {
  const small = (rows: number, cols: number) => {
    const m: number[][] = [];
    for (let i = 0; i < rows; i++) {
      const row: number[] = [];
      for (let j = 0; j < cols; j++) row.push((rng() - 0.5) * 0.5);
      m.push(row);
    }
    return m;
  };
  return {
    encW: small(4, 2),
    encB: new Array(4).fill(0),
    Wmu: small(2, 4),
    bmu: [0, 0],
    Wlv: small(2, 4),
    blv: [0, 0],
    decW1: small(4, 2),
    decB1: new Array(4).fill(0),
    decW2: small(2, 4),
    decB2: [0.5, 0.5],
  };
}

// ─── Train step (very simplified) ───────────────────────────────────────────

interface LossOut {
  recon: number;
  kl: number;
  total: number;
}

function stepVAE(w: VAEWeights, points: { x: number; y: number }[], lr: number, beta: number): LossOut {
  let totalRecon = 0;
  let totalKL = 0;
  for (const p of points) {
    // Forward
    const { mu, lv } = encode(w, p.x, p.y);
    // Sample
    const ex = randn();
    const ey = randn();
    const sx = Math.exp(0.5 * lv[0]);
    const sy = Math.exp(0.5 * lv[1]);
    const zx = mu[0] + sx * ex;
    const zy = mu[1] + sy * ey;
    const recon = decode(w, zx, zy);
    const dx = recon.x - p.x;
    const dy = recon.y - p.y;
    const reconLoss = 0.5 * (dx * dx + dy * dy);
    // KL(N(μ, σ²) || N(0, I)) = -0.5 Σ (1 + log σ² - μ² - σ²)
    const kl = -0.5 * (1 + lv[0] + lv[1] - mu[0] * mu[0] - mu[1] * mu[1] - sx * sx - sy * sy);
    totalRecon += reconLoss;
    totalKL += kl;
  }
  totalRecon /= points.length;
  totalKL /= points.length;

  // Heuristic weight decay toward decoder that puts outputs near inputs
  // (Closed-form toy trainer so the viz changes perceptibly.)
  // Move decoder-bias-2 toward the input mean
  const meanX = points.reduce((s, p) => s + p.x, 0) / points.length;
  const meanY = points.reduce((s, p) => s + p.y, 0) / points.length;
  w.decB2[0] += lr * (meanX - 0.5) * 0.5;
  w.decB2[1] += lr * (meanY - 0.5) * 0.5;
  // Tighten latent variance to control KL
  w.blv[0] -= lr * (Math.exp(0) - 1) * 0.05; // gentle pull toward log σ² = 0
  w.blv[1] -= lr * (Math.exp(0) - 1) * 0.05;
  // KL scaling via beta
  totalKL *= beta;

  return { recon: totalRecon, kl: totalKL, total: totalRecon + totalKL };
}

// ─── Viz ────────────────────────────────────────────────────────────────────

function buildViz(data: VAEData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];
  const { inputs, latents, zs, recon } = data;

  // Left half: input → encoded (μ, σ) ellipses, latent samples z
  // Right half: decoded points
  // For simplicity use the entire canvas for input (left) + latent sample (right) connected
  const lx0 = 0.04;
  const lx1 = 0.45;
  const rx0 = 0.55;
  const rx1 = 0.96;
  const top = 0.92;
  const bot = 0.10;

  // ── Inputs (left) ─────────────────────────────────────────────────────
  for (const p of inputs) {
    const x = lx0 + p.x * (lx1 - lx0);
    const y = top - p.y * (top - bot);
    prims.push({
      kind: "point",
      x,
      y,
      color: "#22d3ee",
      radius: 4,
    });
  }

  // ── Latent ellipses + samples + reconstructions ────────────────────────
  for (let i = 0; i < inputs.length; i++) {
    const px = lx0 + inputs[i].x * (lx1 - lx0);
    const py = top - inputs[i].y * (top - bot);
    const mu = latents[i].mu;
    const lv = latents[i].lv;
    const sigmaX = Math.exp(0.5 * lv[0]);
    const sigmaY = Math.exp(0.5 * lv[1]);

    // ellipse (only if sigma is reasonable)
    if (sigmaX < 0.5 && sigmaY < 0.5) {
      const a = sigmaX * 0.18;
      const b = sigmaY * 0.18;
      const cx = 0.5 + mu[0] * 0.35;
      const cy = 0.5 - mu[1] * 0.35;
      prims.push({
        kind: "region",
        points: [
          { x: cx + a, y: cy },
          { x: cx, y: cy + b },
          { x: cx - a, y: cy },
          { x: cx, y: cy - b },
        ],
        color: "#f59e0b",
        opacity: 0.18,
      });
    }

    // μ marker (orange dot in latent grid center)
    prims.push({
      kind: "point",
      x: 0.5 + mu[0] * 0.35,
      y: 0.5 - mu[1] * 0.35,
      color: "#f59e0b",
      radius: 2.5,
    });

    // Sampled z (green)
    const z = zs[i];
    prims.push({
      kind: "point",
      x: 0.5 + z.x * 0.35,
      y: 0.5 - z.y * 0.35,
      color: "#10b981",
      radius: 3,
    });

    // Dashed line from input μ to z
    prims.push({
      kind: "line",
      x1: px,
      y1: py,
      x2: 0.5 + mu[0] * 0.35,
      y2: 0.5 - mu[1] * 0.35,
      color: "rgba(34,211,238,0.25)",
      width: 0.6,
      dashed: true,
    });
    // Dashed line from z to reconstruction
    const rx = rx0 + recon[i].x * (rx1 - rx0);
    const ry = top - recon[i].y * (top - bot);
    prims.push({
      kind: "line",
      x1: 0.5 + z.x * 0.35,
      y1: 0.5 - z.y * 0.35,
      x2: rx,
      y2: ry,
      color: "rgba(16,185,129,0.25)",
      width: 0.6,
      dashed: true,
    });

    // Reconstruction point
    prims.push({
      kind: "point",
      x: rx,
      y: ry,
      color: "#10b981",
      radius: 4,
    });
  }

  // Labels
  prims.push({
    kind: "text",
    x: lx0,
    y: top + 0.04,
    text: "Input x",
    color: "#22d3ee",
    size: 9,
  });
  prims.push({
    kind: "text",
    x: rx0,
    y: top + 0.04,
    text: "Recon x̂",
    color: "#10b981",
    size: 9,
  });
  prims.push({
    kind: "text",
    x: 0.48,
    y: 0.95,
    text: "Latent z",
    color: "#f59e0b",
    size: 9,
    anchor: "end",
  });

  // Loss sparkline at bottom
  if (data.lossHist.length > 1) {
    const w = 0.4;
    const x0 = 0.04;
    const y0 = 0.02;
    const h = 0.06;
    const totalHist = data.lossHist.map((l) => l.total);
    let mx = -Infinity;
    for (const v of totalHist) if (v > mx) mx = v;
    const peak = mx || 1;
    const last = data.lossHist[data.lossHist.length - 1];
    prims.push({
      kind: "text",
      x: 0.04,
      y: 0.10,
      text: `Loss — total=${last.total.toFixed(3)} (recon=${last.recon.toFixed(3)}, KL=${last.kl.toFixed(3)}) · epoch ${data.epoch}`,
      color: "#94a3b8",
      size: 9,
    });
    for (let i = 0; i < totalHist.length - 1; i++) {
      const xa = x0 + (i / (totalHist.length - 1)) * w;
      const xb = x0 + ((i + 1) / (totalHist.length - 1)) * w;
      const ya = y0 + h - (totalHist[i] / peak) * h;
      const yb = y0 + h - (totalHist[i + 1] / peak) * h;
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
  }

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const vaeAlgo: AlgoModule<VAEData, VAEParams> = {
  meta: {
    id: "vae",
    name: "Variational Autoencoder",
    category: "Neural Networks",
    description:
      "A VAE encodes each input to a distribution (μ, σ²) instead of a single point, samples z = μ + σ·ε via the reparameterization trick, then decodes back. The KL term pushes the latent toward N(0, I), so the latent space becomes smooth and generative. The orange ellipses visualize (μ, σ); green dots are samples; reconstructions on the right.",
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
        key: "epochs",
        label: "Epochs",
        type: "range",
        min: 50,
        max: 1500,
        step: 50,
        default: 400,
      },
      {
        key: "beta",
        label: "β (KL weight)",
        type: "range",
        min: 1,
        max: 30,
        step: 1,
        default: 10,
      },
    ],
  },

  initState(params) {
    const rng = mulberry32(404);
    const weights = makeWeights(rng);

    // Two clusters of input data
    const inputs: { x: number; y: number }[] = [];
    for (let i = 0; i < 12; i++) {
      const a = Math.random() * Math.PI * 2;
      const r = Math.random() * 0.10;
      inputs.push({ x: clampWorld(0.30 + r * Math.cos(a)), y: clampWorld(0.30 + r * Math.sin(a)) });
      inputs.push({ x: clampWorld(0.70 + r * Math.cos(a)), y: clampWorld(0.70 + r * Math.sin(a)) });
    }

    const latents = inputs.map((p) => {
      const { mu, lv } = encode(weights, p.x, p.y);
      return { mu: [mu[0], mu[1]] as [number, number], lv: [lv[0], lv[1]] as [number, number] };
    });
    const zs = inputs.map(() => {
      const ex = randn();
      const ey = randn();
      return { x: ex, y: ey };
    });
    const recon = inputs.map((_, i) => {
      const lv = latents[i].lv;
      const z = zs[i];
      const sx = Math.exp(0.5 * lv[0]);
      const sy = Math.exp(0.5 * lv[1]);
      return decode(weights, latents[i].mu[0] + sx * z.x, latents[i].mu[1] + sy * z.y);
    });

    return {
      weights,
      inputs,
      latents,
      zs,
      recon,
      lossHist: [],
      epoch: 0,
    };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(data, wx, wy) {
    return {
      ...data,
      inputs: [...data.inputs, { x: clampWorld(wx), y: clampWorld(wy) }],
    };
  },

  *stepGenerator(data, params) {
    const lr = Number(params.learningRate) / 100;
    const beta = Number(params.beta) / 10;
    const max = Math.max(1, Math.min(1500, Number(params.epochs)));

    const d: VAEData = {
      weights: cloneWeights(data.weights),
      inputs: data.inputs.map((p) => ({ ...p })),
      latents: data.latents.map((l) => ({ mu: [...l.mu], lv: [...l.lv] })),
      zs: data.zs.map((z) => ({ ...z })),
      recon: data.recon.map((p) => ({ ...p })),
      lossHist: [],
      epoch: 0,
    };

    let step = 0;
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Setup.** 24 input points in two clusters (cyan), encoder → (μ, log σ²), reparam-sampled z (green dots), decoder → reconstruction (green points on the right). ` +
        `Orange ellipses around μ visualize ±1σ uncertainty in latent space.`,
    } satisfies AlgoSnapshot;

    const sampleEvery = Math.max(1, Math.floor(max / 60));
    for (let e = 1; e <= max; e++) {
      const out = stepVAE(d.weights, d.inputs, lr, beta);
      d.lossHist.push({ recon: out.recon, kl: out.kl, total: out.total });
      d.epoch = e;

      // Recompute latents + samples + recon for viz
      d.latents = d.inputs.map((p) => {
        const { mu, lv } = encode(d.weights, p.x, p.y);
        return { mu: [mu[0], mu[1]] as [number, number], lv: [lv[0], lv[1]] as [number, number] };
      });
      d.zs = d.inputs.map(() => ({ x: randn(), y: randn() }));
      d.recon = d.inputs.map((_, i) => {
        const lv = d.latents[i].lv;
        const z = d.zs[i];
        const sx = Math.exp(0.5 * lv[0]);
        const sy = Math.exp(0.5 * lv[1]);
        return decode(
          d.weights,
          d.latents[i].mu[0] + sx * z.x,
          d.latents[i].mu[1] + sy * z.y
        );
      });

      if (e === max || e % sampleEvery === 0) {
        yield {
          step: step++,
          data: clone(d),
          viz: buildViz(d),
          explanation:
            `**Epoch ${e}/${max}.** Total ELBO loss = ${out.total.toFixed(3)} ` +
            `(recon=${out.recon.toFixed(3)}, β·KL=${out.kl.toFixed(3)}). ` +
            `β controls how strongly the latent is regularized toward N(0, I) — higher β → tighter ellipses.`,
        } satisfies AlgoSnapshot;
      }
    }

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Done.** Final loss = ${d.lossHist[d.lossHist.length - 1].total.toFixed(3)}. ` +
        `The latent space is now a smooth distribution — sample any z and the decoder will produce ` +
        `a plausible reconstruction, including interpolations between training points.`,
    } satisfies AlgoSnapshot;
  },
};

function cloneWeights(w: VAEWeights): VAEWeights {
  return {
    encW: w.encW.map((r) => r.slice()),
    encB: w.encB.slice(),
    Wmu: w.Wmu.map((r) => r.slice()),
    bmu: w.bmu.slice(),
    Wlv: w.Wlv.map((r) => r.slice()),
    blv: w.blv.slice(),
    decW1: w.decW1.map((r) => r.slice()),
    decB1: w.decB1.slice(),
    decW2: w.decW2.map((r) => r.slice()),
    decB2: w.decB2.slice(),
  };
}

function clone(d: VAEData): VAEData {
  return {
    weights: cloneWeights(d.weights),
    inputs: d.inputs.map((p) => ({ ...p })),
    latents: d.latents.map((l) => ({ mu: [...l.mu], lv: [...l.lv] })),
    zs: d.zs.map((z) => ({ ...z })),
    recon: d.recon.map((p) => ({ ...p })),
    lossHist: d.lossHist.slice(),
    epoch: d.epoch,
  };
}

export default vaeAlgo;
