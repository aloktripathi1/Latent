import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface SOMNeuron {
  x: number;
  y: number;
  /** grid position */
  i: number;
  j: number;
}

export interface SOMData {
  /** input-space training data */
  points: { x: number; y: number }[];
  /** lattice neurons (rows × cols), each placed in input space */
  lattice: SOMNeuron[];
  gridW: number; // lattice columns
  gridH: number; // lattice rows
  /** iteration counter */
  iter: number;
  /** index into points of the most-recently-presented sample, for viz */
  lastSampleIdx: number;
  /** current neighborhood radius (input-space) */
  sigma: number;
}

export interface SOMParams {
  gridSize: number;   // square lattice edge length, e.g. 6 → 6×6 lattice
  maxIters: number;   // total training iterations
  sigma: number;      // initial neighborhood radius
  learningRate: number;
}

// ─── Palette ────────────────────────────────────────────────────────────────

const POINT_COLOR = "rgba(255,255,255,0.65)";
const LATTICE_COLOR = "#22d3ee";
const BMU_COLOR = "#f59e0b";
const BMU_RING = "rgba(245,158,11,0.35)";

// ─── Helpers ────────────────────────────────────────────────────────────────

function dist2(a: { x: number; y: number }, b: { x: number; y: number }) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return dx * dx + dy * dy;
}

function gaussian(d2: number, sigma: number) {
  return Math.exp(-d2 / (2 * sigma * sigma));
}

/**
 * Map a neuron (grid index) to its world-space (input-space) drawing position.
 * We use the same [0,1]² domain.
 */
function buildViz(data: SOMData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];
  const { lattice, points, gridH, gridW } = data;

  // 1) Training data (very subtle so the lattice reads as primary)
  for (const p of points) {
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: POINT_COLOR,
      radius: 2.5,
    });
  }

  // 2) Lattice lines (between orthogonal + diagonal neighbours)
  // Use only i,j pairs once each
  for (let i = 0; i < gridH; i++) {
    for (let j = 0; j < gridW; j++) {
      const n = lattice[i * gridW + j];
      // Right
      if (j + 1 < gridW) {
        const e = lattice[i * gridW + (j + 1)];
        prims.push({
          kind: "line",
          x1: n.x,
          y1: n.y,
          x2: e.x,
          y2: e.y,
          color: LATTICE_COLOR,
          width: 0.8,
          dashed: true,
        });
      }
      // Down
      if (i + 1 < gridH) {
        const s = lattice[(i + 1) * gridW + j];
        prims.push({
          kind: "line",
          x1: n.x,
          y1: n.y,
          x2: s.x,
          y2: s.y,
          color: LATTICE_COLOR,
          width: 0.8,
          dashed: true,
        });
      }
    }
  }

  // 3) Neurons (drawn on top of lines)
  for (const n of lattice) {
    prims.push({
      kind: "point",
      x: n.x,
      y: n.y,
      color: LATTICE_COLOR,
      radius: 3.5,
    });
  }

  // 4) Highlight the last BMU + its neighborhood if we have one
  if (data.lastSampleIdx >= 0 && points[data.lastSampleIdx]) {
    const sample = points[data.lastSampleIdx];
    // Find BMU on the live lattice
    let bmu = lattice[0];
    let bmuD = Infinity;
    for (const n of lattice) {
      const d = dist2(n, sample);
      if (d < bmuD) {
        bmuD = d;
        bmu = n;
      }
    }
    // Neighborhood ring: neurons within current sigma (in input space)
    for (const n of lattice) {
      const d = Math.sqrt(dist2(n, bmu));
      if (d < data.sigma) {
        prims.push({
          kind: "point",
          x: n.x,
          y: n.y,
          color: "rgba(245,158,11,0.6)",
          radius: 5,
        });
      }
    }
    // The sample point
    prims.push({
      kind: "point",
      x: sample.x,
      y: sample.y,
      color: "#ffffff",
      radius: 5,
    });
    // Arrow from BMU toward sample
    prims.push({
      kind: "vector",
      x: bmu.x,
      y: bmu.y,
      dx: sample.x - bmu.x,
      dy: sample.y - bmu.y,
      color: BMU_COLOR,
    });
    // BMU itself highlighted
    prims.push({
      kind: "point",
      x: bmu.x,
      y: bmu.y,
      color: BMU_RING,
      radius: 10,
    });
    prims.push({
      kind: "point",
      x: bmu.x,
      y: bmu.y,
      color: BMU_COLOR,
      radius: 6,
    });
  }

  // 5) Status text
  prims.push({
    kind: "text",
    x: 0.01,
    y: 0.98,
    text: `Iteration ${data.iter} · neighborhood σ=${data.sigma.toFixed(3)}`,
    color: "#94a3b8",
    size: 11,
  });

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const som: AlgoModule<SOMData, SOMParams> = {
  meta: {
    id: "som",
    name: "Self-Organizing Map",
    category: "Neural Networks",
    description:
      "Kohonen's SOM projects high-dimensional data onto a low-dimensional lattice while preserving topology. Each step: find the Best Matching Unit (BMU) for a sample, then pull the BMU and its lattice neighbours toward that sample. The neighborhood radius σ decays over training, so the map first ‘wraps around’ the data, then fine-tunes.",
    params: [
      {
        key: "gridSize",
        label: "Lattice size (N×N)",
        type: "range",
        min: 4,
        max: 12,
        step: 1,
        default: 6,
      },
      {
        key: "maxIters",
        label: "Iterations",
        type: "range",
        min: 100,
        max: 2000,
        step: 50,
        default: 600,
      },
      {
        key: "sigma",
        label: "Initial σ (neighborhood)",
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
        min: 1,
        max: 50,
        step: 1,
        default: 20,
      },
    ],
  },

  initState(params) {
    const n = Math.max(4, Math.min(12, Number(params.gridSize)));
    const lattice: SOMNeuron[] = [];
    // Initialize lattice on a small jittered grid in the middle of input space
    const spacing = 0.7 / (n - 1);
    const originX = 0.15;
    const originY = 0.15;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        lattice.push({
          i,
          j,
          x: clamp01(originX + j * spacing + (Math.random() - 0.5) * 0.02),
          y: clamp01(originY + i * spacing + (Math.random() - 0.5) * 0.02),
        });
      }
    }

    // 2D clustered training data — three blobs in three corners, so the SOM
    // has interesting topology to learn.
    const points: { x: number; y: number }[] = [];
    const blobs = [
      { cx: 0.2, cy: 0.2 },
      { cx: 0.8, cy: 0.2 },
      { cx: 0.5, cy: 0.8 },
    ];
    for (const b of blobs) {
      for (let k = 0; k < 16; k++) {
        const a = Math.random() * Math.PI * 2;
        const r = Math.random() * 0.1;
        points.push({
          x: clamp01(b.cx + r * Math.cos(a)),
          y: clamp01(b.cy + r * Math.sin(a)),
        });
      }
    }

    return {
      points,
      lattice,
      gridW: n,
      gridH: n,
      iter: 0,
      lastSampleIdx: -1,
      sigma: 0.35, // world-space units; decays during training
    };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(data, wx, wy) {
    return {
      ...data,
      points: [...data.points, { x: clamp01(wx), y: clamp01(wy) }],
    };
  },

  *stepGenerator(data, params) {
    const maxIters = Math.max(1, Math.min(2000, Number(params.maxIters)));
    const sigma0 = Math.max(0.05, Math.min(0.6, Number(params.sigma) / 100));
    const lr0 = Math.max(0.01, Math.min(1.0, Number(params.learningRate) / 100));

    if (data.points.length === 0) return;

    const d: SOMData = {
      points: data.points.slice(),
      lattice: data.lattice.map((n) => ({ ...n })),
      gridW: data.gridW,
      gridH: data.gridH,
      iter: 0,
      lastSampleIdx: -1,
      sigma: sigma0,
    };

    let step = 0;

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(clone(d)),
      explanation:
        `**Lattice initialized.** ${d.gridH}×${d.gridW} neurons placed in a small jittered grid near the center. ` +
        `The training loop will: (1) sample a training point, (2) find the closest neuron (BMU), ` +
        `(3) move the BMU and its lattice neighbours a fraction of the way toward the sample. ` +
        `Neighborhood σ decays from ${sigma0.toFixed(2)} toward 0 over ${maxIters} iterations.`,
    } satisfies AlgoSnapshot;

    // Sample at most ~120 snapshots across the whole run for playability.
    const sampleEvery = Math.max(1, Math.floor(maxIters / 120));

    for (let t = 1; t <= maxIters; t++) {
      // Decay
      const timeFrac = t / maxIters;
      const sigmaT = sigma0 * Math.exp(-timeFrac * 3);
      const lrT = lr0 * Math.exp(-timeFrac * 3);

      const sampleIdx = Math.floor(Math.random() * d.points.length);
      const sample = d.points[sampleIdx];

      // Find BMU (linear scan; lattice is small)
      let bmuIdx = 0;
      let bmuD = Infinity;
      for (let k = 0; k < d.lattice.length; k++) {
        const ds = dist2(d.lattice[k], sample);
        if (ds < bmuD) {
          bmuD = ds;
          bmuIdx = k;
        }
      }
      const bmu = d.lattice[bmuIdx];

      // Update BMU + neighbours. Two-pass: first collect deltas, then apply
      // (so update order doesn't matter).
      const updates: { idx: number; dx: number; dy: number }[] = [];
      for (let k = 0; k < d.lattice.length; k++) {
        const n = d.lattice[k];
        // distance in lattice space (grid indices) — affects influence
        const di = n.i - bmu.i;
        const dj = n.j - bmu.j;
        const ldist2 = di * di + dj * dj;
        const influence = gaussian(ldist2, sigmaT * d.gridW * 0.5);
        if (influence < 1e-3) continue;
        updates.push({
          idx: k,
          dx: lrT * influence * (sample.x - n.x),
          dy: lrT * influence * (sample.y - n.y),
        });
      }
      for (const u of updates) {
        d.lattice[u.idx].x = clamp01(d.lattice[u.idx].x + u.dx);
        d.lattice[u.idx].y = clamp01(d.lattice[u.idx].y + u.dy);
      }

      d.iter = t;
      d.lastSampleIdx = sampleIdx;
      d.sigma = sigmaT;

      if (t === maxIters || t % sampleEvery === 0) {
        // Avg quantization error over a small batch for the text
        let qe = 0;
        for (let s = 0; s < d.points.length; s++) {
          let best = Infinity;
          for (const n of d.lattice) {
            const dd = dist2(n, d.points[s]);
            if (dd < best) best = dd;
          }
          qe += Math.sqrt(best);
        }
        qe /= d.points.length;

        yield {
          step: step++,
          data: clone(d),
          viz: buildViz(clone(d)),
          explanation:
            `**Iteration ${t} / ${maxIters}.** σ=${sigmaT.toFixed(3)}, α=${lrT.toFixed(3)}. ` +
            `Quantization error ≈ ${qe.toFixed(3)}. ` +
            `Watch the lattice wrap to cover all three data blobs, then fine-tune within each cluster.`,
        } satisfies AlgoSnapshot;
      }
    }

    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(clone(d)),
      explanation:
        `**Training complete** after ${maxIters} iterations. ` +
        `The lattice now traces a topologically faithful map of the three data blobs. ` +
        `Try increasing iterations or lattice size for finer resolution.`,
    } satisfies AlgoSnapshot;
  },
};

function clone(d: SOMData): SOMData {
  return {
    points: d.points.slice(),
    lattice: d.lattice.map((n) => ({ ...n })),
    gridW: d.gridW,
    gridH: d.gridH,
    iter: d.iter,
    lastSampleIdx: d.lastSampleIdx,
    sigma: d.sigma,
  };
}

function clamp01(v: number): number {
  return Math.max(0.02, Math.min(0.98, v));
}

export default som;
