import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface PCAPoint {
  x: number;
  y: number;
  /** projected coordinate on PC1 (filled after PCA) */
  proj: number | null;
}

export interface PCAData {
  points: PCAPoint[];
  /** candidate eigenvector (x, y) being refined by power iteration */
  vx: number;
  vy: number;
  /** pre-computed mean */
  mx: number;
  my: number;
  /** true PC1 after convergence (filled at end) */
  pc1x: number;
  pc1y: number;
  /** explained variance ratio of PC1 (vs. PC2) */
  explained: number;
  /** iteration counter */
  iter: number;
}

export interface PCAParams {
  /** number of power-iteration steps to animate */
  maxIter: number;
  /** spread of the synthetic data */
  spread: number;
}

// ─── Palette ────────────────────────────────────────────────────────────────

const RAW_COLOR = "#4b5563";
const CENTERED_COLOR = "#a3a3a3";
const PROJECTED_COLOR = "#22d3ee";
const PC1_COLOR = "#f59e0b";

// ─── Math ───────────────────────────────────────────────────────────────────

function dot(ax: number, ay: number, bx: number, by: number) {
  return ax * bx + ay * by;
}

function magnitude(x: number, y: number) {
  return Math.sqrt(x * x + y * y);
}

function normalize(x: number, y: number): [number, number] {
  const m = magnitude(x, y) || 1;
  return [x / m, y / m];
}

/** Apply covariance to a vector: C · v */
function applyCov(
  vx: number,
  vy: number,
  cx: number[][] // 2×2 covariance matrix
): [number, number] {
  return [cx[0][0] * vx + cx[0][1] * vy, cx[1][0] * vx + cx[1][1] * vy];
}

function buildViz(data: PCAData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];
  const { points, vx, vy, mx, my } = data;

  // Reference axes through mean
  prims.push({
    kind: "line",
    x1: 0,
    y1: my,
    x2: 1,
    y2: my,
    color: "rgba(255,255,255,0.08)",
    width: 1,
    dashed: true,
  });
  prims.push({
    kind: "line",
    x1: mx,
    y1: 0,
    x2: mx,
    y2: 1,
    color: "rgba(255,255,255,0.08)",
    width: 1,
    dashed: true,
  });

  // Mean marker
  prims.push({
    kind: "point",
    x: mx,
    y: my,
    color: "#ffffff",
    radius: 4,
  });
  prims.push({
    kind: "point",
    x: mx,
    y: my,
    color: "#000000",
    radius: 2,
  });

  // Raw points
  for (const p of points) {
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: RAW_COLOR,
      radius: 3,
    });
  }

  // Projected points (only if computed)
  for (const p of points) {
    if (p.proj === null) continue;
    const px = mx + p.proj * vx;
    const py = my + p.proj * vy;
    // Drop line from raw to projection
    prims.push({
      kind: "line",
      x1: p.x,
      y1: p.y,
      x2: px,
      y2: py,
      color: "rgba(34,211,238,0.3)",
      width: 0.6,
      dashed: true,
    });
    prims.push({
      kind: "point",
      x: px,
      y: py,
      color: PROJECTED_COLOR,
      radius: 3.5,
    });
  }

  // Current candidate eigenvector (the line through mean, in direction (vx,vy))
  // Extend it both ways to the canvas edge using parametric: mean + t*v = (mx+t*vx, my+t*vy)
  // Solve for canvas edges tMin/tMax along each axis
  const ex = extendLine(mx, my, vx, vy);
  if (ex) {
    prims.push({
      kind: "line",
      x1: ex[0],
      y1: ex[1],
      x2: ex[2],
      y2: ex[3],
      color: PC1_COLOR,
      width: 2,
    });
    // Arrowhead at +v end
    prims.push({
      kind: "vector",
      x: mx,
      y: my,
      dx: vx * 0.4,
      dy: vy * 0.4,
      color: PC1_COLOR,
    });
  }

  return prims;
}

/** Find canvas-edge intersection of the line (mx,my) + t*(vx,vy). */
function extendLine(
  mx: number,
  my: number,
  vx: number,
  vy: number
): [number, number, number, number] | null {
  if (magnitude(vx, vy) < 1e-6) return null;
  let tMin = -Infinity;
  let tMax = Infinity;
  // x in [0,1]
  if (Math.abs(vx) > 1e-6) {
    const t1 = (0 - mx) / vx;
    const t2 = (1 - mx) / vx;
    tMin = Math.max(tMin, Math.min(t1, t2));
    tMax = Math.min(tMax, Math.max(t1, t2));
  } else if (mx < 0 || mx > 1) {
    return null;
  }
  // y in [0,1]
  if (Math.abs(vy) > 1e-6) {
    const t1 = (0 - my) / vy;
    const t2 = (1 - my) / vy;
    tMin = Math.max(tMin, Math.min(t1, t2));
    tMax = Math.min(tMax, Math.max(t1, t2));
  } else if (my < 0 || my > 1) {
    return null;
  }
  if (tMin >= tMax) return null;
  // Use a bit of margin so the line isn't clipped right at the edge
  const tA = tMin + (tMax - tMin) * 0.02;
  const tB = tMin + (tMax - tMin) * 0.98;
  return [mx + tA * vx, my + tA * vy, mx + tB * vx, my + tB * vy];
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const pca: AlgoModule<PCAData, PCAParams> = {
  meta: {
    id: "pca",
    name: "Principal Component Analysis",
    category: "Neural Networks",
    description:
      "PCA finds the direction of maximum variance in the data. We compute it by power iteration on the covariance matrix: starting from a random unit vector, repeatedly apply the covariance and renormalize. The vector converges to the first principal component — the direction along which the data varies most.",
    params: [
      {
        key: "maxIter",
        label: "Power iterations",
        type: "range",
        min: 1,
        max: 30,
        step: 1,
        default: 12,
      },
      {
        key: "spread",
        label: "Data spread",
        type: "range",
        min: 5,
        max: 40,
        step: 1,
        default: 18,
      },
    ],
  },

  initState(params) {
    const spread = Number(params.spread) / 200;
    // Elongated Gaussian blob aligned along a diagonal so PC1 is non-trivial.
    // Build by sampling along u=(0.7,0.7)/√2 with noise perpendicular.
    const u = [0.85, 0.45];
    const um = magnitude(u[0], u[1]);
    u[0] /= um;
    u[1] /= um;
    const orth = [-u[1], u[0]];
    const pts: PCAPoint[] = [];
    for (let k = 0; k < 32; k++) {
      const along = (Math.random() - 0.5) * 0.5;
      const across = (Math.random() - 0.5) * spread;
      const wx = 0.5 + along * u[0] + across * orth[0];
      const wy = 0.5 + along * u[1] + across * orth[1];
      pts.push({
        x: Math.max(0.04, Math.min(0.96, wx)),
        y: Math.max(0.04, Math.min(0.96, wy)),
        proj: null,
      });
    }
    // Random initial candidate
    const angle = Math.random() * Math.PI;
    const v0: [number, number] = [Math.cos(angle), Math.sin(angle)];
    return {
      points: pts,
      vx: v0[0],
      vy: v0[1],
      mx: 0,
      my: 0,
      pc1x: 0,
      pc1y: 0,
      explained: 0,
      iter: 0,
    };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(data, wx, wy) {
    return {
      ...data,
      points: [...data.points, { x: wx, y: wy, proj: null }],
    };
  },

  *stepGenerator(data, params) {
    const maxIter = Math.max(1, Math.min(30, Number(params.maxIter)));
    const d: PCAData = {
      points: data.points.map((p) => ({ ...p })),
      vx: data.vx,
      vy: data.vy,
      mx: 0,
      my: 0,
      pc1x: 0,
      pc1y: 0,
      explained: 0,
      iter: 0,
    };
    if (d.points.length < 2) return;

    let step = 0;

    // ── Step 0: raw data, before centering ─────────────────────────────
    const mxRaw = d.points.reduce((s, p) => s + p.x, 0) / d.points.length;
    const myRaw = d.points.reduce((s, p) => s + p.y, 0) / d.points.length;
    yield {
      step: step++,
      data: { ...d, mx: mxRaw, my: myRaw },
      viz: buildViz({ ...d, mx: mxRaw, my: myRaw }),
      explanation:
        `**Raw data.** ${d.points.length} points drawn from an elongated Gaussian blob. ` +
        `Mean (x̄, ȳ) ≈ (${mxRaw.toFixed(2)}, ${myRaw.toFixed(2)}). ` +
        `PCA will first center the data, then find the direction that maximizes variance.`,
    } satisfies AlgoSnapshot;

    // ── Center the data (keep raw positions; subtract mean for covariance) ─
    const cx = d.points.map((p) => p.x - mxRaw);
    const cy = d.points.map((p) => p.y - myRaw);
    d.mx = mxRaw;
    d.my = myRaw;

    // Covariance matrix
    let sxx = 0, sxy = 0, syy = 0;
    for (let k = 0; k < cx.length; k++) {
      sxx += cx[k] * cx[k];
      sxy += cx[k] * cy[k];
      syy += cy[k] * cy[k];
    }
    const n = cx.length;
    const cov: number[][] = [
      [sxx / n, sxy / n],
      [sxy / n, syy / n],
    ];

    yield {
      step: step++,
      data: { ...d, points: d.points.map((p) => ({ ...p })) },
      viz: buildViz(d),
      explanation:
        `**Data centered.** The cross-hair marks the mean (x̄, ȳ). ` +
        `Covariance matrix C = [[${cov[0][0].toFixed(3)}, ${cov[0][1].toFixed(3)}], ` +
        `[${cov[1][0].toFixed(3)}, ${cov[1][1].toFixed(3)}]]. ` +
        `Now we run power iteration: v ← C · v, then renormalize.`,
    } satisfies AlgoSnapshot;

    // ── Power iteration ────────────────────────────────────────────────
    // Normalize initial v
    let v = normalize(d.vx, d.vy);
    d.vx = v[0];
    d.vy = v[1];

    yield {
      step: step++,
      data: { ...d, points: d.points.map((p) => ({ ...p })) },
      viz: buildViz(d),
      explanation:
        `**Iteration 0.** Initial random unit vector v₀ = (${v[0].toFixed(2)}, ${v[1].toFixed(2)}). ` +
        `The orange arrow is our current estimate of PC1 — it will rotate toward the direction of maximum variance.`,
    } satisfies AlgoSnapshot;

    for (let t = 1; t <= maxIter; t++) {
      const [avx, avy] = applyCov(d.vx, d.vy, cov);
      v = normalize(avx, avy);
      d.vx = v[0];
      d.vy = v[1];
      d.iter = t;

      // Rayleigh quotient = vᵀ C v (≈ eigenvalue λ₁)
      const lambda = dot(d.vx, d.vy, cov[0][0] * d.vx + cov[0][1] * d.vy, cov[1][0] * d.vx + cov[1][1] * d.vy);

      yield {
        step: step++,
        data: { ...d, points: d.points.map((p) => ({ ...p })) },
        viz: buildViz(d),
        explanation:
          `**Iteration ${t}.** vₜ = C·vₜ₋₁ (then renormalized). ` +
          `v = (${v[0].toFixed(3)}, ${v[1].toFixed(3)}). ` +
          `Rayleigh quotient λ ≈ ${lambda.toFixed(4)} = variance along v.`,
      } satisfies AlgoSnapshot;
    }

    // ── Compute projections + explained variance ratio ──────────────────
    const projections = d.points.map((p) => {
      const dx = p.x - d.mx;
      const dy = p.y - d.my;
      return dot(dx, dy, d.vx, d.vy);
    });
    let varProj = 0;
    for (const proj of projections) varProj += proj * proj;
    varProj /= n;
    const totalVar = cov[0][0] + cov[1][1];
    const explained = totalVar > 0 ? varProj / totalVar : 0;

    const pointsWithProj = d.points.map((p, i) => ({ ...p, proj: projections[i] }));
    d.pc1x = d.vx;
    d.pc1y = d.vy;
    d.explained = explained;

    yield {
      step: step++,
      data: { ...d, points: pointsWithProj },
      viz: buildViz({ ...d, points: pointsWithProj }),
      explanation:
        `**Converged.** v = (${d.vx.toFixed(3)}, ${d.vy.toFixed(3)}) is the first principal component. ` +
        `Projected each point onto PC1 (cyan) — these are the 1-D coordinates. ` +
        `PC1 explains ${(explained * 100).toFixed(1)}% of total variance.`,
    } satisfies AlgoSnapshot;
  },
};

export default pca;