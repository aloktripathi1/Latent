// ─── Viz Primitives ────────────────────────────────────────────────────────

export interface VizPoint {
  kind: "point";
  x: number;
  y: number;
  color?: string;
  radius?: number;
  label?: string;
}

export interface VizLine {
  kind: "line";
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  color?: string;
  width?: number;
  dashed?: boolean;
}

export interface VizRegion {
  kind: "region";
  points: { x: number; y: number }[];
  color?: string;
  opacity?: number;
}

export interface VizVector {
  kind: "vector";
  x: number;
  y: number;
  dx: number;
  dy: number;
  color?: string;
}

export interface VizHeatmapCell {
  kind: "heatmap";
  grid: number[][];
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  colorScale?: [string, string];
}

export interface VizText {
  kind: "text";
  x: number;
  y: number;
  text: string;
  color?: string;
  size?: number;
  anchor?: CanvasTextAlign;
}

export type VizPrimitive =
  | VizPoint
  | VizLine
  | VizRegion
  | VizVector
  | VizHeatmapCell
  | VizText;

// ─── Algorithm Snapshot ────────────────────────────────────────────────────

export interface AlgoSnapshot {
  step: number;
  data: unknown;
  viz: VizPrimitive[];
  explanation: string;
}

// ─── Algorithm Module ──────────────────────────────────────────────────────

export interface AlgoParam {
  key: string;
  label: string;
  type: "range" | "select";
  min?: number;
  max?: number;
  step?: number;
  options?: { value: string | number; label: string }[];
  default: number | string;
}

export interface AlgoMeta {
  id: string;
  name: string;
  category: string;
  description: string;
  params: AlgoParam[];
}

export interface AlgoModule<TData = unknown, TParams = Record<string, number | string>> {
  meta: AlgoMeta;
  /** Return the initial canvas data (user-editable before running) */
  initState: (params: TParams) => TData;
  /** Generator that yields snapshots for each algorithm step */
  stepGenerator: (data: TData, params: TParams) => Generator<AlgoSnapshot, void, unknown>;
  /** Optional: render viz for the canvas BEFORE Run is pressed (defaults to no-op). */
  getInitialViz?: (data: TData, params: TParams) => VizPrimitive[];
  /** Optional: handle a click on the canvas BEFORE Run. Return updated data or null to ignore. */
  onCanvasClick?: (data: TData, worldX: number, worldY: number, params: TParams) => TData | null;
}
