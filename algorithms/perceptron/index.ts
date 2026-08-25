import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";

// ─── Types ──────────────────────────────────────────────────────────────────

type Label = -1 | 1;

export interface PerceptronPoint {
  x: number;
  y: number;
  label: Label;
}

export interface PerceptronData {
  points: PerceptronPoint[];
  /** weights (w1, w2) and bias */
  w1: number;
  w2: number;
  b: number;
}

export interface PerceptronParams {
  learningRate: number;
  maxEpochs: number;
}

// ─── Palette ────────────────────────────────────────────────────────────────

const POS_COLOR = "#10b981"; // green = +1
const NEG_COLOR = "#ef4444"; // red  = -1
const BOUNDARY_COLOR = "#f59e0b"; // amber
const MIS_PRED_COLOR = "#f43f5e";

// ─── RNG (deterministic from params, so re-runs reproduce) ─────────────────

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashParams(p: PerceptronParams): number {
  // Stable hash from (learningRate, maxEpochs)
  return Math.floor((p.learningRate * 1000) * 31 + p.maxEpochs * 17);
}

// ─── Helpers ────────────────────────────────────────────────────────────────

function predict(
  p: PerceptronPoint,
  w1: number,
  w2: number,
  b: number
): Label {
  return w1 * p.x + w2 * p.y + b >= 0 ? 1 : -1;
}

/**
 * Build the boundary line as two points on the world canvas.
 * Decision boundary: w1*x + w2*y + b = 0  ⇒  y = -(w1*x + b)/w2
 * If w2 is tiny, draw a near-vertical line x = -b/w1.
 */
function boundaryLine(
  w1: number,
  w2: number,
  b: number
): [number, number, number, number] | null {
  if (Math.abs(w2) < 1e-6) {
    if (Math.abs(w1) < 1e-6) return null;
    const x = -b / w1;
    return [x, 0, x, 1];
  }
  const y0 = -(b) / w2;
  const y1 = -(w1 + b) / w2;
  return [0, y0, 1, y1];
}

function classifyAll(
  data: PerceptronData
): { correct: number; total: number; mistakes: PerceptronPoint[] } {
  let correct = 0;
  const mistakes: PerceptronPoint[] = [];
  for (const p of data.points) {
    if (predict(p, data.w1, data.w2, data.b) === p.label) correct++;
    else mistakes.push(p);
  }
  return { correct, total: data.points.length, mistakes };
}

function buildViz(data: PerceptronData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];
  const { w1, w2, b, points } = data;

  // Decision boundary
  const bl = boundaryLine(w1, w2, b);
  if (bl) {
    const [x1, y1, x2, y2] = bl;
    prims.push({
      kind: "line",
      x1,
      y1: Math.max(-0.2, Math.min(1.2, y1)),
      x2,
      y2: Math.max(-0.2, Math.min(1.2, y2)),
      color: BOUNDARY_COLOR,
      width: 2,
    });
    // Normal vector (perpendicular to boundary, pointing toward + region)
    // Direction of + side: gradient of f(x,y) = w1*x+w2*y+b is (w1,w2)
    const normMag = Math.sqrt(w1 * w1 + w2 * w2) || 1;
    const nx = w1 / normMag;
    const ny = w2 / normMag;
    // Pick a centroid-ish anchor on the boundary — use a point near the middle of the canvas
    const mid: [number, number] = Math.abs(w2) < 1e-6
      ? [-b / (w1 || 1), 0.5]
      : [0.5, -(w1 * 0.5 + b) / (w2 || 1e-6)];
    prims.push({
      kind: "vector",
      x: mid[0],
      y: mid[1],
      dx: nx * 0.18,
      dy: ny * 0.18,
      color: BOUNDARY_COLOR,
    });
  }

  // Misclassified points first (under), then rest on top
  const mistakes = classifyAll(data).mistakes;
  const mistakeSet = new Set(mistakes);

  for (const p of points) {
    if (mistakeSet.has(p)) continue;
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: p.label === 1 ? POS_COLOR : NEG_COLOR,
      radius: 4,
    });
  }
  for (const p of mistakes) {
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: MIS_PRED_COLOR,
      radius: 6,
    });
    // ring
    prims.push({
      kind: "point",
      x: p.x,
      y: p.y,
      color: "#ffffff",
      radius: 7,
    });
  }
  return prims;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const perceptron: AlgoModule<PerceptronData, PerceptronParams> = {
  meta: {
    id: "perceptron",
    name: "Perceptron",
    category: "Neural Networks",
    description:
      "Rosenblatt's classic linear classifier. Iterates over the training set; for each misclassified point (x, y) it nudges the weight vector in the direction of the correct class. Converges if the data is linearly separable.",
    params: [
      {
        key: "learningRate",
        label: "Learning rate (η)",
        type: "range",
        min: 1,
        max: 100,
        step: 1,
        default: 10,
      },
      {
        key: "maxEpochs",
        label: "Max epochs",
        type: "range",
        min: 1,
        max: 30,
        step: 1,
        default: 15,
      },
    ],
  },

  initState(_params) {
    // Two linearly-separable Gaussian blobs.
    const rng = Math.random; // init viz randomness is fine here; stepGenerator is seeded
    const pts: PerceptronPoint[] = [];
    // Class +1: bottom-left blob
    for (let i = 0; i < 18; i++) {
      pts.push({
        x: clamp(0.18 + (rng() - 0.5) * 0.22),
        y: clamp(0.22 + (rng() - 0.5) * 0.22),
        label: 1,
      });
    }
    // Class -1: top-right blob
    for (let i = 0; i < 18; i++) {
      pts.push({
        x: clamp(0.78 + (rng() - 0.5) * 0.22),
        y: clamp(0.78 + (rng() - 0.5) * 0.22),
        label: -1,
      });
    }
    return { points: pts, w1: 0, w2: 0, b: 0 };
  },

  getInitialViz(data) {
    return data.points.map((p) => ({
      kind: "point" as const,
      x: p.x,
      y: p.y,
      color: p.label === 1 ? POS_COLOR : NEG_COLOR,
      radius: 4,
    }));
  },

  onCanvasClick(data, wx, wy) {
    // Default to label +1; cycle on subsequent clicks between +1 and -1.
    const last = data.points[data.points.length - 1];
    const nextLabel: Label = last && last.label === 1 ? -1 : 1;
    return {
      ...data,
      points: [...data.points, { x: wx, y: wy, label: nextLabel }],
    };
  },

  *stepGenerator(data, params) {
    const lr = Number(params.learningRate);
    const maxEpochs = Math.max(1, Math.min(30, Number(params.maxEpochs)));
    const rng = mulberry32(hashParams(params));

    // Work on a deep copy so the initial canvas data isn't mutated.
    let w1 = rng() * 0.4 - 0.2;
    let w2 = rng() * 0.4 - 0.2;
    let b = rng() * 0.4 - 0.2;

    const points = data.points.map((p) => ({ ...p }));
    if (points.length === 0) return;

    let step = 0;

    yield {
      step: step++,
      data: { points, w1, w2, b },
      viz: buildViz({ points, w1, w2, b }),
      explanation:
        `**Initial random weights.** w = (${w1.toFixed(3)}, ${w2.toFixed(3)}), b = ${b.toFixed(3)}. ` +
        `The perceptron rule: for each misclassified point (x, y) with true label t ∈ {-1, +1}, ` +
        `w ← w + η·t·x and b ← b + η·t.`,
    } satisfies AlgoSnapshot;

    for (let epoch = 1; epoch <= maxEpochs; epoch++) {
      const order = [...points.keys()];
      // Shuffle within the epoch for stochastic perceptron.
      for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
      }

      let updatesThisEpoch = 0;
      for (const idx of order) {
        const p = points[idx];
        const pred = predict(p, w1, w2, b);
        if (pred !== p.label) {
          w1 += lr * p.label * p.x;
          w2 += lr * p.label * p.y;
          b += lr * p.label;
          updatesThisEpoch++;
        }
      }

      const cls = classifyAll({ points, w1, w2, b });
      const acc = cls.total === 0 ? 0 : cls.correct / cls.total;

      yield {
        step: step++,
        data: { points, w1, w2, b },
        viz: buildViz({ points, w1, w2, b }),
        explanation:
          `**Epoch ${epoch}** complete. ${updatesThisEpoch} weight update${updatesThisEpoch === 1 ? "" : "s"} this epoch. ` +
          `Accuracy: ${(acc * 100).toFixed(0)}% (${cls.correct}/${cls.total}). ` +
          `Current w = (${w1.toFixed(3)}, ${w2.toFixed(3)}), b = ${b.toFixed(3)}.`,
      } satisfies AlgoSnapshot;

      if (cls.mistakes.length === 0) {
        yield {
          step: step++,
          data: { points, w1, w2, b },
          viz: buildViz({ points, w1, w2, b }),
          explanation:
            `**Converged.** All ${cls.total} points are correctly classified — the data is linearly separable and the perceptron found a separating hyperplane after ${epoch} epoch${epoch === 1 ? "" : "s"}.`,
        } satisfies AlgoSnapshot;
        return;
      }
    }

    const final = classifyAll({ points, w1, w2, b });
    yield {
      step: step++,
      data: { points, w1, w2, b },
      viz: buildViz({ points, w1, w2, b }),
      explanation:
        `**Max epochs (${maxEpochs}) reached.** Final accuracy: ${final.correct}/${final.total}. ` +
        `If the data isn't linearly separable, the perceptron never converges — try removing overlap or switching to logistic regression.`,
    } satisfies AlgoSnapshot;
  },
};

function clamp(v: number) {
  return Math.max(0.02, Math.min(0.98, v));
}

export default perceptron;
