import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface TSNEPoint {
  /** original high-D coordinate (input) — also stored in 2D for cluster blob */
  hx: number;
  hy: number;
  /** current low-D embedding */
  yx: number;
  yy: number;
  /** cluster label for color */
  cluster: number;
}

export interface TSNEData {
  points: TSNEPoint[];
  /** input-space pairwise affinities (precomputed) */
  P: number[][];
  /** current iteration / phase */
  iter: number;
  /** current gradient sum (for text) */
  gradNorm: number;
}

export interface TSNEParams {
  perplexity: number; // 5–50
  learningRate: number; // 5–100
  iterations: number; // 100–1000
}

// ─── Palette ────────────────────────────────────────────────────────────────

const CLUSTER_COLORS = [
  "#6366f1", "#10b981", "#f59e0b", "#ef4444",
  "#8b5cf6", "#06b6d4", "#f97316", "#84cc16",
];

// ─── t-SNE Math ─────────────────────────────────────────────────────────────

/**
 * Compute symmetric input affinities P with a target perplexity.
 * Binary-search per-row for the bandwidth sigma_i that yields
 * H(P_i) = log(perplexity). Then symmetrize: p_ij = (p_i|j + p_j|i)/2N.
 */
function computeInputAffinities(
  points: { hx: number; hy: number }[],
  targetPerplexity: number
): number[][] {
  const N = points.length;
  const targetH = Math.log(targetPerplexity);
  const P: number[][] = Array.from({ length: N }, () => new Array(N).fill(0));

  // Squared euclidean
  const D: number[][] = [];
  for (let i = 0; i < N; i++) {
    D.push([]);
    for (let j = 0; j < N; j++) {
      const dx = points[i].hx - points[j].hx;
      const dy = points[i].hy - points[j].hy;
      D[i].push(dx * dx + dy * dy);
    }
  }

  const PERPLEXITY_TOL = 1e-5;
  const PERPLEXITY_MAX_ITER = 50;

  for (let i = 0; i < N; i++) {
    let betaMin = -Infinity;
    let betaMax = Infinity;
    let beta = 1.0;
    let H: number;
    const Pi: number[] = new Array(N).fill(0);

    for (let iter = 0; iter < PERPLEXITY_MAX_ITER; iter++) {
      // Pi[j] ∝ exp(-beta * D[i][j]) for j ≠ i
      let sum = 0;
      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        Pi[j] = Math.exp(-beta * D[i][j]);
        sum += Pi[j];
      }
      if (sum === 0) {
        // Numerical failure: bail
        for (let j = 0; j < N; j++) Pi[j] = 0;
        break;
      }
      // Normalize
      for (let j = 0; j < N; j++) Pi[j] /= sum;

      // Compute entropy H = -Σ p log p
      H = 0;
      for (let j = 0; j < N; j++) {
        if (Pi[j] > 1e-12) H -= Pi[j] * Math.log(Pi[j]);
      }

      const Hdiff = H - targetH;
      if (Math.abs(Hdiff) < PERPLEXITY_TOL) break;
      if (Hdiff > 0) {
        betaMin = beta;
        beta = betaMax === Infinity ? beta * 2 : (beta + betaMax) / 2;
      } else {
        betaMax = beta;
        beta = betaMin === -Infinity ? beta / 2 : (beta + betaMin) / 2;
      }
    }
    for (let j = 0; j < N; j++) P[i][j] = Pi[j];
  }

  // Symmetrize and scale (van der Maaten convention: (Pij + Pji) / (2N))
  const total = 2 * N;
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      const v = (P[i][j] + P[j][i]) / total;
      P[i][j] = v;
      P[j][i] = v;
    }
  }
  // Set diagonal to zero (and clip tiny values to avoid -Infinity in log)
  const EPS = 1e-12;
  for (let i = 0; i < N; i++) {
    P[i][i] = 0;
    for (let j = 0; j < N; j++) {
      if (P[i][j] < EPS) P[i][j] = EPS;
    }
  }

  return P;
}

/** Low-D affinities using Student-t (df=1) kernel: q_ij = (1 + ||yi-yj||²)^-1 / Z */
function lowDimAffinities(points: { yx: number; yy: number }[]): {
  Q: number[][];
  norm: number;
} {
  const N = points.length;
  const Q: number[][] = Array.from({ length: N }, () => new Array(N).fill(0));
  let sum = 0;
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      const dx = points[i].yx - points[j].yx;
      const dy = points[i].yy - points[j].yy;
      const v = 1.0 / (1.0 + dx * dx + dy * dy);
      Q[i][j] = v;
      Q[j][i] = v;
      sum += 2 * v;
    }
  }
  // Normalize
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      Q[i][j] /= sum || 1;
      if (i === j) Q[i][j] = 0;
    }
  }
  return { Q, norm: sum };
}

/** Compute gradient of KL(P || Q) w.r.t. y, and the update. */
function tsneGradient(
  points: { yx: number; yy: number }[],
  P: number[][]
): { dyx: number[]; dyy: number[]; gradNorm: number } {
  const N = points.length;
  const { Q } = lowDimAffinities(points);
  const dyx = new Array(N).fill(0);
  const dyy = new Array(N).fill(0);

  for (let i = 0; i < N; i++) {
    let sumGradX = 0;
    let sumGradY = 0;
    for (let j = 0; j < N; j++) {
      if (i === j) continue;
      const pij = P[i][j];
      const qij = Q[i][j];
      const dx = points[i].yx - points[j].yx;
      const dy = points[i].yy - points[j].yy;
      // dC/dy_i for Student-t kernel = 4 * (p_ij - q_ij) * (y_i - y_j) * (1 + ||yi-yj||²)^-1
      const factor = 4 * (pij - qij) * (1.0 / (1.0 + dx * dx + dy * dy));
      sumGradX += factor * dx;
      sumGradY += factor * dy;
    }
    dyx[i] = sumGradX;
    dyy[i] = sumGradY;
  }

  let gradNorm = 0;
  for (let i = 0; i < N; i++) gradNorm += Math.sqrt(dyx[i] * dyx[i] + dyy[i] * dyy[i]);
  gradNorm /= N;

  return { dyx, dyy, gradNorm };
}

// ─── Viz ────────────────────────────────────────────────────────────────────

function buildViz(data: TSNEData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];
  // Cluster centers as faint rings in the background — purely decorative hint
  // of input structure. Skipped to keep the canvas clean.

  for (const p of data.points) {
    prims.push({
      kind: "point",
      x: p.yx,
      y: p.yy,
      color: CLUSTER_COLORS[p.cluster % CLUSTER_COLORS.length],
      radius: 4,
    });
  }

  prims.push({
    kind: "text",
    x: 0.01,
    y: 0.98,
    text: `Iter ${data.iter} · |grad| ≈ ${data.gradNorm.toFixed(3)}`,
    color: "#94a3b8",
    size: 11,
  });

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const tsne: AlgoModule<TSNEData, TSNEParams> = {
  meta: {
    id: "tsne",
    name: "t-SNE",
    category: "Neural Networks",
    description:
      "t-Distributed Stochastic Neighbor Embedding maps high-dimensional data to 2D by matching two probability distributions: P (Gaussian affinities in input space) and Q (Student-t affinities in 2D embedding). It minimizes KL(P||Q) by gradient descent — clusters in the input space form visible clusters in the embedding.",
    params: [
      {
        key: "perplexity",
        label: "Perplexity",
        type: "range",
        min: 5,
        max: 50,
        step: 1,
        default: 20,
      },
      {
        key: "learningRate",
        label: "Learning rate",
        type: "range",
        min: 5,
        max: 200,
        step: 5,
        default: 50,
      },
      {
        key: "iterations",
        label: "Iterations",
        type: "range",
        min: 100,
        max: 2000,
        step: 50,
        default: 600,
      },
    ],
  },

  initState(_params) {
    // Three small Gaussian blobs in input space.
    const blobs = [
      { cx: 0.25, cy: 0.25 },
      { cx: 0.75, cy: 0.25 },
      { cx: 0.5, cy: 0.78 },
    ];
    const points: TSNEPoint[] = [];
    blobs.forEach((b, idx) => {
      for (let k = 0; k < 16; k++) {
        const a = Math.random() * Math.PI * 2;
        const r = Math.random() * 0.08;
        const hx = clamp01(b.cx + r * Math.cos(a));
        const hy = clamp01(b.cy + r * Math.sin(a));
        points.push({
          hx,
          hy,
          yx: Math.random(),
          yy: Math.random(),
          cluster: idx,
        });
      }
    });
    return { points, P: [], iter: 0, gradNorm: 0 };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(data, wx, wy) {
    // Add a single point in cluster 0
    return {
      ...data,
      points: [
        ...data.points,
        { hx: wx, hy: wy, yx: wx, yy: wy, cluster: 0 },
      ],
    };
  },

  *stepGenerator(data, params) {
    const perp = Math.max(1, Number(params.perplexity));
    const lr = Math.max(1, Number(params.learningRate));
    const maxIter = Math.max(1, Math.min(2000, Number(params.iterations)));

    const d: TSNEData = {
      points: data.points.map((p) => ({ ...p })),
      P: [],
      iter: 0,
      gradNorm: 0,
    };
    if (d.points.length < 2) return;

    let step = 0;

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(clone(d)),
      explanation:
        `**Initial random embedding.** ${d.points.length} points colored by their original 3 input clusters, ` +
        `placed at random positions. We'll now compute pairwise input-space affinities ` +
        `P (Gaussian kernel with binary-search-tuned per-point bandwidth for perplexity = ${perp}).`,
    } satisfies AlgoSnapshot;

    d.P = computeInputAffinities(d.points, perp);

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(clone(d)),
      explanation:
        `**P computed.** For each pair (i, j), pᵢⱼ ∝ exp(-‖xᵢ - xⱼ‖² / 2σᵢ²). ` +
        `σᵢ is chosen per point so each row has entropy = log(${perp}). ` +
        `P is symmetrized and normalized by 2N. Now we'll run gradient descent on KL(P‖Q).`,
    } satisfies AlgoSnapshot;

    const sampleEvery = Math.max(1, Math.floor(maxIter / 80));

    // Momentum-style update buffer
    const vyx = new Array(d.points.length).fill(0);
    const vyy = new Array(d.points.length).fill(0);
    const momentum = 0.5;
    const finalMomentum = 0.8;
    const momentumSwitchAt = Math.floor(maxIter / 4);

    for (let t = 1; t <= maxIter; t++) {
      const { dyx, dyy, gradNorm } = tsneGradient(d.points, d.P);
      const m = t < momentumSwitchAt ? momentum : finalMomentum;

      let gsum = 0;
      for (let i = 0; i < d.points.length; i++) {
        vyx[i] = m * vyx[i] - lr * dyx[i];
        vyy[i] = m * vyy[i] - lr * dyy[i];
        d.points[i].yx += vyx[i];
        d.points[i].yy += vyy[i];
        gsum += Math.sqrt(vyx[i] * vyx[i] + vyy[i] * vyy[i]);
      }
      d.gradNorm = gsum / d.points.length;
      d.iter = t;

      if (t === maxIter || t % sampleEvery === 0) {
        yield {
          step: step++,
          data: clone(d),
          viz: buildViz(clone(d)),
          explanation:
            `**Iteration ${t} / ${maxIter}.** Momentum = ${m.toFixed(2)}, η = ${lr}. ` +
            `Gradient magnitude ≈ ${d.gradNorm.toFixed(3)}. ` +
            `Watch clusters pull apart and tight groups form as Q reshapes to match P.`,
        } satisfies AlgoSnapshot;
      }
    }

    // Final cluster separation score
    const means: { x: number; y: number; n: number }[] = [];
    for (const p of d.points) {
      const m = means[p.cluster] ?? { x: 0, y: 0, n: 0 };
      m.x += p.yx;
      m.y += p.yy;
      m.n += 1;
      means[p.cluster] = m;
    }
    for (const m of means) {
      if (m.n > 0) {
        m.x /= m.n;
        m.y /= m.n;
      }
    }
    let within = 0;
    let between = 0;
    for (const p of d.points) {
      const m = means[p.cluster];
      within += Math.sqrt((p.yx - m.x) ** 2 + (p.yy - m.y) ** 2);
    }
    within /= d.points.length;
    for (let a = 0; a < means.length; a++) {
      for (let b = a + 1; b < means.length; b++) {
        between += Math.sqrt((means[a].x - means[b].x) ** 2 + (means[a].y - means[b].y) ** 2);
      }
    }
    between /= Math.max(1, (means.length * (means.length - 1)) / 2);
    const sep = between / (within + 1e-6);

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(clone(d)),
      explanation:
        `**Done.** Average within-cluster radius = ${within.toFixed(3)}; between-cluster distance = ${between.toFixed(3)}; ` +
        `separation ratio ≈ ${sep.toFixed(2)}. Higher = tighter, more isolated clusters. ` +
        `Try a higher perplexity to capture broader neighborhoods.`,
    } satisfies AlgoSnapshot;
  },
};

function clone(d: TSNEData): TSNEData {
  return {
    points: d.points.map((p) => ({ ...p })),
    P: d.P, // matrix is read-only; share reference
    iter: d.iter,
    gradNorm: d.gradNorm,
  };
}

function clamp01(v: number): number {
  return Math.max(0.02, Math.min(0.98, v));
}

export default tsne;
