import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";
import { clampWorld, mulberry32 } from "../_shared";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface GDTrajectory {
  /** optimizer identifier */
  name: string;
  /** positions visited */
  path: { x: number; y: number }[];
  /** color */
  color: string;
}

export interface GDData {
  /** Three optimizers to compare */
  sgd: GDTrajectory;
  momentum: GDTrajectory;
  adam: GDTrajectory;
  /** which step we're at (any trajectory's length) */
  step: number;
  /** cache for momentum/adam state */
  v_sgd_m: { x: number; y: number }; // momentum buffer for momentum optimizer
  v_adam_m: { x: number; y: number };
  v_adam_v: { x: number; y: number };
  v_adam_t: number;
}

export interface GDParams {
  learningRate: number; // /100
  steps: number; // 20..200
}

// ─── Loss landscape ─────────────────────────────────────────────────────────

/**
 * Non-convex 2D loss landscape.
 *   L(x, y) = 1.5*(x - 0.6)^2 + (y - 0.5)^2 + 0.6*sin(4*(x+y)) + 0.4*cos(3*x - 2*y)
 * Has a saddle-shaped basin; clearly different paths for different optimizers.
 */
function loss(x: number, y: number): number {
  const cx = x - 0.6;
  const cy = y - 0.5;
  return 1.5 * cx * cx + cy * cy + 0.6 * Math.sin(4 * (x + y)) + 0.4 * Math.cos(3 * x - 2 * y);
}

/** ∂L/∂x, ∂L/∂y */
function grad(x: number, y: number): [number, number] {
  const cx = x - 0.6;
  const dL_dcx = 3.0 * cx; // d/dx of 1.5*cx^2
  // d/dx [0.6 sin(4(x+y))] = 0.6*4*cos(4*(x+y))
  const a = 4 * (x + y);
  const sinA = Math.sin(a);
  const cosA = Math.cos(a);
  // d/dx [0.4 cos(3x - 2y)] = 0.4 * (-sin(3x-2y)) * 3
  const b = 3 * x - 2 * y;
  const sinB = Math.sin(b);
  const cosB = Math.cos(b);

  const gx =
    dL_dcx +
    0.6 * 4 * cosA +
    0.4 * (-3 * sinB);
  const gy =
    2 * (y - 0.5) +
    0.6 * 4 * cosA +
    0.4 * (2 * sinB);
  return [gx, gy];
}

// ─── Heatmap of the landscape ───────────────────────────────────────────────

function buildLandscape(): number[][] {
  const N = 36;
  const grid: number[][] = [];
  for (let r = 0; r < N; r++) {
    const row: number[] = [];
    for (let c = 0; c < N; c++) {
      const wx = c / (N - 1);
      const wy = (N - 1 - r) / (N - 1);
      row.push(loss(wx, wy));
    }
    grid.push(row);
  }
  return grid;
}

// ─── Viz ────────────────────────────────────────────────────────────────────

function buildViz(data: GDData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];

  // Landscape heatmap
  prims.push({
    kind: "heatmap",
    grid: buildLandscape(),
    xMin: 0,
    xMax: 1,
    yMin: 0,
    yMax: 1,
    colorScale: ["#0f172a", "#f59e0b"],
  });

  // Draw each trajectory
  for (const traj of [data.sgd, data.momentum, data.adam]) {
    const pts = traj.path;
    if (pts.length === 0) continue;
    // Lines between successive points
    for (let i = 0; i < pts.length - 1; i++) {
      prims.push({
        kind: "line",
        x1: pts[i].x,
        y1: pts[i].y,
        x2: pts[i + 1].x,
        y2: pts[i + 1].y,
        color: traj.color,
        width: 1.5,
      });
    }
    // Points
    for (const p of pts) {
      prims.push({
        kind: "point",
        x: p.x,
        y: p.y,
        color: traj.color,
        radius: 1.6,
      });
    }
    // Current position highlighted
    const cur = pts[pts.length - 1];
    prims.push({
      kind: "point",
      x: cur.x,
      y: cur.y,
      color: "#ffffff",
      radius: 4,
    });
    prims.push({
      kind: "point",
      x: cur.x,
      y: cur.y,
      color: traj.color,
      radius: 3,
    });
  }

  // Initial point marker (small ring at the start of each)
  for (const traj of [data.sgd, data.momentum, data.adam]) {
    if (traj.path.length === 0) continue;
    const s = traj.path[0];
    prims.push({
      kind: "point",
      x: s.x,
      y: s.y,
      color: "rgba(255,255,255,0.5)",
      radius: 6,
    });
  }

  // Title legend
  prims.push({
    kind: "text",
    x: 0.01,
    y: 0.97,
    text: `Step ${data.step}  ·  ▬ ${data.sgd.name}  ·  ▬ ${data.momentum.name}  ·  ▬ ${data.adam.name}`,
    color: "#cbd5e1",
    size: 10,
  });

  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const gradientDescent: AlgoModule<GDData, GDParams> = {
  meta: {
    id: "gradient-descent",
    name: "Gradient Descent Variants",
    category: "Neural Networks",
    description:
      "Compare three optimizers on the same non-convex loss landscape, all starting from the same point: vanilla SGD (no memory), SGD with momentum (exponentially-weighted past gradients), and Adam (per-coordinate adaptive learning rates). Watch them diverge around the saddle.",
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
        key: "steps",
        label: "Steps",
        type: "range",
        min: 20,
        max: 200,
        step: 5,
        default: 60,
      },
    ],
  },

  initState(_params) {
    return {
      sgd: { name: "SGD", color: "#22d3ee", path: [{ x: 0.85, y: 0.85 }] },
      momentum: { name: "Momentum", color: "#f59e0b", path: [{ x: 0.85, y: 0.85 }] },
      adam: { name: "Adam", color: "#a3e635", path: [{ x: 0.85, y: 0.85 }] },
      step: 0,
      v_sgd_m: { x: 0, y: 0 },
      v_adam_m: { x: 0, y: 0 },
      v_adam_v: { x: 0, y: 0 },
      v_adam_t: 0,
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
    const max = Math.max(1, Math.min(200, Number(params.steps)));

    // Helper: perform one optimizer step on (x,y), update history & momentum buffers
    const last = (t: GDTrajectory) => t.path[t.path.length - 1];

    let step = 0;

    yield {
      step: step++,
      data: clone(data),
      viz: buildViz(data),
      explanation:
        `**Three optimizers, same loss landscape, same start.** ` +
        `Warm-yellow shading = high loss, dark blue = low loss. ` +
        `The landscape has a saddle so optimizer dynamics differ visibly. ` +
        `SGD: ${data.sgd.name} (no memory).  Momentum: SGD + 0.9·past grad.  Adam: adaptive per-coordinate rates.`,
    } satisfies AlgoSnapshot;

    for (let t = 1; t <= max; t++) {
      // ── SGD ───────────────────────────────────────────────────────────
      {
        const p = last(data.sgd);
        const [gx, gy] = grad(p.x, p.y);
        const nx = clampWorld(p.x - lr * gx);
        const ny = clampWorld(p.y - lr * gy);
        data.sgd.path.push({ x: nx, y: ny });
      }
      // ── Momentum ──────────────────────────────────────────────────────
      {
        const p = last(data.momentum);
        const [gx, gy] = grad(p.x, p.y);
        const beta = 0.9;
        data.v_sgd_m.x = beta * data.v_sgd_m.x + gx;
        data.v_sgd_m.y = beta * data.v_sgd_m.y + gy;
        const nx = clampWorld(p.x - lr * data.v_sgd_m.x);
        const ny = clampWorld(p.y - lr * data.v_sgd_m.y);
        data.momentum.path.push({ x: nx, y: ny });
      }
      // ── Adam ──────────────────────────────────────────────────────────
      {
        const p = last(data.adam);
        const [gx, gy] = grad(p.x, p.y);
        data.v_adam_t += 1;
        const t1 = data.v_adam_t;
        const beta1 = 0.9;
        const beta2 = 0.999;
        const eps = 1e-8;
        data.v_adam_m.x = beta1 * data.v_adam_m.x + (1 - beta1) * gx;
        data.v_adam_m.y = beta1 * data.v_adam_m.y + (1 - beta1) * gy;
        data.v_adam_v.x = beta2 * data.v_adam_v.x + (1 - beta2) * gx * gx;
        data.v_adam_v.y = beta2 * data.v_adam_v.y + (1 - beta2) * gy * gy;
        const mhX = data.v_adam_m.x / (1 - Math.pow(beta1, t1));
        const mhY = data.v_adam_m.y / (1 - Math.pow(beta1, t1));
        const vhX = data.v_adam_v.x / (1 - Math.pow(beta2, t1));
        const vhY = data.v_adam_v.y / (1 - Math.pow(beta2, t1));
        const dx = (lr * mhX) / (Math.sqrt(vhX) + eps);
        const dy = (lr * mhY) / (Math.sqrt(vhY) + eps);
        const nx = clampWorld(p.x - dx);
        const ny = clampWorld(p.y - dy);
        data.adam.path.push({ x: nx, y: ny });
      }

      data.step = t;

      yield {
        step: step++,
        data: clone(data),
        viz: buildViz(data),
        explanation:
          `**Step ${t}/${max}.** Current positions and accumulated paths. ` +
          `Momentum accumulates past gradients, gaining speed through valleys. ` +
          `Adam normalizes by a running estimate of per-coordinate gradient variance.`,
      } satisfies AlgoSnapshot;
    }

    const finalLosses = {
      sgd: loss(last(data.sgd).x, last(data.sgd).y),
      momentum: loss(last(data.momentum).x, last(data.momentum).y),
      adam: loss(last(data.adam).x, last(data.adam).y),
    };
    yield {
      step: step++,
      data: clone(data),
      viz: buildViz(data),
      explanation:
        `**Done.** Final losses — SGD: ${finalLosses.sgd.toFixed(3)}, ` +
        `Momentum: ${finalLosses.momentum.toFixed(3)}, Adam: ${finalLosses.adam.toFixed(3)}. ` +
        `Lower = closer to a basin. Try lower learning rates to see oscillation near narrow valleys.`,
    } satisfies AlgoSnapshot;
  },
};

function clone(d: GDData): GDData {
  return {
    sgd: { name: d.sgd.name, color: d.sgd.color, path: d.sgd.path.map((p) => ({ ...p })) },
    momentum: {
      name: d.momentum.name,
      color: d.momentum.color,
      path: d.momentum.path.map((p) => ({ ...p })),
    },
    adam: { name: d.adam.name, color: d.adam.color, path: d.adam.path.map((p) => ({ ...p })) },
    step: d.step,
    v_sgd_m: { ...d.v_sgd_m },
    v_adam_m: { ...d.v_adam_m },
    v_adam_v: { ...d.v_adam_v },
    v_adam_t: d.v_adam_t,
  };
}

export default gradientDescent;
