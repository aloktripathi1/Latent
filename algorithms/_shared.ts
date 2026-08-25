// ─── Shared utilities for algorithm modules ─────────────────────────────────

/** Deterministic 32-bit PRNG — same seed always produces the same sequence. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Fast string hash (used for seeding PRNGs from param values). */
export function hashString(s: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/** Clamp v into [lo, hi]. */
export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/** Clamp into the world-canvas domain [0.02, 0.98] so points/lines never
 *  sit on top of the axis frame. */
export function clampWorld(v: number): number {
  return clamp(v, 0.02, 0.98);
}

/** Linear interpolation: lerp(t, a, b) = a + t*(b - a). */
export function lerp(t: number, a: number, b: number): number {
  return a + t * (b - a);
}

const SQRT_HALF = Math.sqrt(0.5);

/** Standard normal sample via Box–Muller. */
export function randn(rng: () => number = Math.random): number {
  // Avoid log(0)
  let u = rng();
  while (u <= 1e-12) u = rng();
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Sigmoid. */
export function sigmoid(z: number): number {
  // Numerically stable
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
    return e / (1 + e);
}
