import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";

// ─── Palette ────────────────────────────────────────────────────────────────

export const CLUSTER_COLORS = [
  "#6366f1", "#f59e0b", "#10b981", "#ef4444",
  "#8b5cf6", "#06b6d4", "#f97316", "#84cc16",
];

// ─── Types ──────────────────────────────────────────────────────────────────

export interface KMeansPoint {
  x: number;
  y: number;
  cluster: number; // -1 = unassigned
}

export interface KMeansCentroid {
  x: number;
  y: number;
  cluster: number;
}

export interface KMeansData {
  points: KMeansPoint[];
  centroids: KMeansCentroid[];
}

export interface KMeansParams {
  k: number;
  maxIter: number;
}

// ─── Helpers ────────────────────────────────────────────────────────────────

function dist(ax: number, ay: number, bx: number, by: number) {
  const dx = ax - bx, dy = ay - by;
  return Math.sqrt(dx * dx + dy * dy);
}

function randomCentroids(points: KMeansPoint[], k: number): KMeansCentroid[] {
  // k-means++ initialization
  const centroids: KMeansCentroid[] = [];
  const chosen = new Set<number>();

  // Pick first centroid randomly
  const first = Math.floor(Math.random() * points.length);
  chosen.add(first);
  centroids.push({ x: points[first].x, y: points[first].y, cluster: 0 });

  for (let i = 1; i < k; i++) {
    // Weight by squared distance to nearest centroid
    const dists = points.map((p, idx) => {
      if (chosen.has(idx)) return 0;
      const minD = Math.min(
        ...centroids.map((c) => dist(p.x, p.y, c.x, c.y))
      );
      return minD * minD;
    });
    const total = dists.reduce((a, b) => a + b, 0);
    let r = Math.random() * total;
    let picked = 0;
    for (let j = 0; j < dists.length; j++) {
      r -= dists[j];
      if (r <= 0) { picked = j; break; }
    }
    chosen.add(picked);
    centroids.push({ x: points[picked].x, y: points[picked].y, cluster: i });
  }
  return centroids;
}

function buildViz(
  points: KMeansPoint[],
  centroids: KMeansCentroid[],
  phase: "assign" | "move" | "done",
  iteration: number
): VizPrimitive[] {
  const prims: VizPrimitive[] = [];

  // Lines from each point to its centroid (only during assign phase)
  if (phase === "assign") {
    for (const pt of points) {
      if (pt.cluster === -1) continue;
      const c = centroids[pt.cluster];
      if (!c) continue;
      prims.push({
        kind: "line",
        x1: pt.x, y1: pt.y,
        x2: c.x, y2: c.y,
        color: hexAlpha(CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length], 0.2),
        width: 0.5,
      });
    }
  }

  // Data points
  for (const pt of points) {
    const color =
      pt.cluster >= 0
        ? CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length]
        : "#4b5563";
    prims.push({
      kind: "point",
      x: pt.x,
      y: pt.y,
      color,
      radius: 4,
    });
  }

  // Centroids — larger, marked with ×
  for (const c of centroids) {
    const color = CLUSTER_COLORS[c.cluster % CLUSTER_COLORS.length];
    prims.push({
      kind: "point",
      x: c.x,
      y: c.y,
      color,
      radius: 9,
      label: "✕",
    });
    // Bright ring
    prims.push({
      kind: "point",
      x: c.x,
      y: c.y,
      color: "rgba(255,255,255,0.8)",
      radius: 11,
    });
    prims.push({
      kind: "point",
      x: c.x,
      y: c.y,
      color,
      radius: 9,
    });
  }

  // Step label
  prims.push({
    kind: "text",
    x: 0.01,
    y: 0.98,
    text: phase === "done"
      ? `Converged after ${iteration} iteration${iteration !== 1 ? "s" : ""}`
      : `Iteration ${iteration} — ${phase === "assign" ? "assign points" : "move centroids"}`,
    color: "#94a3b8",
    size: 11,
  });

  return prims;
}

function hexAlpha(hex: string, alpha: number): string {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

// ─── Algorithm Module ────────────────────────────────────────────────────────

const kmeans: AlgoModule<KMeansData, KMeansParams> = {
  meta: {
    id: "kmeans",
    name: "K-Means Clustering",
    category: "Clustering",
    description:
      "Partitions points into K clusters by alternating between assigning each point to its nearest centroid and recomputing centroids as cluster means. Initializes with k-means++.",
    params: [
      {
        key: "k",
        label: "K (clusters)",
        type: "range",
        min: 2,
        max: 8,
        step: 1,
        default: 3,
      },
      {
        key: "maxIter",
        label: "Max iterations",
        type: "range",
        min: 1,
        max: 30,
        step: 1,
        default: 10,
      },
    ],
  },

  initState(params) {
    // Gaussian blobs for the initial demo
    const points: KMeansPoint[] = [];
    const k = Number(params.k);
    const perCluster = Math.floor(40 / k);

    for (let c = 0; c < k; c++) {
      const cx = 0.15 + Math.random() * 0.7;
      const cy = 0.15 + Math.random() * 0.7;
      for (let i = 0; i < perCluster; i++) {
        const angle = Math.random() * Math.PI * 2;
        const r = Math.random() * 0.12;
        points.push({
          x: Math.max(0.02, Math.min(0.98, cx + r * Math.cos(angle))),
          y: Math.max(0.02, Math.min(0.98, cy + r * Math.sin(angle))),
          cluster: -1,
        });
      }
    }
    return { points, centroids: [] };
  },

  getInitialViz(data) {
    return (data.points ?? []).map((p) => ({
      kind: "point" as const,
      x: p.x,
      y: p.y,
      color: "#4b5563",
      radius: 4,
    }));
  },

  onCanvasClick(data, wx, wy) {
    return {
      ...data,
      points: [...(data.points ?? []), { x: wx, y: wy, cluster: -1 }],
    };
  },

  *stepGenerator(data, params) {
    const k = Math.max(2, Math.min(8, Number(params.k)));
    const maxIter = Math.max(1, Math.min(30, Number(params.maxIter)));

    if (data.points.length < k) return;

    // Deep-copy to avoid mutating original
    let points: KMeansPoint[] = data.points.map((p) => ({ ...p, cluster: -1 }));
    let centroids = randomCentroids(points, k);

    let step = 0;

    // Yield initial state — centroids placed, no assignments yet
    yield {
      step: step++,
      data: { points: structuredClone(points), centroids: structuredClone(centroids) },
      viz: buildViz(points, centroids, "assign", 0),
      explanation:
        "Centroids initialized with **k-means++**: each successive centroid is chosen with probability proportional to its squared distance from already-chosen centroids. This spreads them out for faster convergence.",
    } satisfies AlgoSnapshot;

    for (let iter = 1; iter <= maxIter; iter++) {
      // ── Assignment step ──────────────────────────────────────────────────
      let anyChanged = false;
      for (const pt of points) {
        let bestCluster = 0;
        let bestDist = Infinity;
        for (const c of centroids) {
          const d = dist(pt.x, pt.y, c.x, c.y);
          if (d < bestDist) { bestDist = d; bestCluster = c.cluster; }
        }
        if (pt.cluster !== bestCluster) anyChanged = true;
        pt.cluster = bestCluster;
      }

      yield {
        step: step++,
        data: { points: structuredClone(points), centroids: structuredClone(centroids) },
        viz: buildViz(points, centroids, "assign", iter),
        explanation:
          `**Assignment** (iter ${iter}): Each point is assigned to the nearest centroid using Euclidean distance. ` +
          (anyChanged
            ? `${points.filter((p) => p.cluster !== -1).length} points reassigned.`
            : "No points changed cluster — convergence check."),
      } satisfies AlgoSnapshot;

      if (!anyChanged && iter > 1) {
        yield {
          step: step++,
          data: { points: structuredClone(points), centroids: structuredClone(centroids) },
          viz: buildViz(points, centroids, "done", iter - 1),
          explanation:
            `**Converged** after ${iter - 1} iteration${iter - 1 !== 1 ? "s" : ""}. No point changed cluster in the last assignment step, so the algorithm has reached a stable partition.`,
        } satisfies AlgoSnapshot;
        return;
      }

      // ── Update step ──────────────────────────────────────────────────────
      const newCentroids = centroids.map((c) => {
        const clusterPts = points.filter((p) => p.cluster === c.cluster);
        if (clusterPts.length === 0) return { ...c };
        const mx = clusterPts.reduce((s, p) => s + p.x, 0) / clusterPts.length;
        const my = clusterPts.reduce((s, p) => s + p.y, 0) / clusterPts.length;
        return { ...c, x: mx, y: my };
      });

      centroids = newCentroids;

      yield {
        step: step++,
        data: { points: structuredClone(points), centroids: structuredClone(centroids) },
        viz: buildViz(points, centroids, "move", iter),
        explanation:
          `**Update** (iter ${iter}): Each centroid moves to the **mean** (average x, average y) of all points currently assigned to it. ` +
          `Cluster sizes: ${centroids.map((c, i) => `C${i + 1}=${points.filter((p) => p.cluster === c.cluster).length}`).join(", ")}.`,
      } satisfies AlgoSnapshot;
    }

    yield {
      step: step++,
      data: { points: structuredClone(points), centroids: structuredClone(centroids) },
      viz: buildViz(points, centroids, "done", maxIter),
      explanation: `**Max iterations (${maxIter}) reached**. The algorithm stopped without converging — try increasing max iterations or reducing K.`,
    } satisfies AlgoSnapshot;
  },
};

export default kmeans;
