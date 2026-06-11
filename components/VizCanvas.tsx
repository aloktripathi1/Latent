"use client";
import { useEffect, useRef, useCallback } from "react";
import type { VizPrimitive, VizPoint, VizLine, VizRegion, VizVector, VizHeatmapCell, VizText } from "@/lib/types";

interface Props {
  primitives: VizPrimitive[];
  width: number;
  height: number;
  /** World coordinate bounds — defaults to [0,1] x [0,1] */
  xDomain?: [number, number];
  yDomain?: [number, number];
  onCanvasClick?: (worldX: number, worldY: number) => void;
  className?: string;
}

function lerp(t: number, a: number, b: number) {
  return a + t * (b - a);
}

export default function VizCanvas({
  primitives,
  width,
  height,
  xDomain = [0, 1],
  yDomain = [0, 1],
  onCanvasClick,
  className = "",
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const toScreen = useCallback(
    (wx: number, wy: number): [number, number] => {
      const pad = 32;
      const sx = pad + ((wx - xDomain[0]) / (xDomain[1] - xDomain[0])) * (width - pad * 2);
      const sy = height - pad - ((wy - yDomain[0]) / (yDomain[1] - yDomain[0])) * (height - pad * 2);
      return [sx, sy];
    },
    [width, height, xDomain, yDomain]
  );

  const toWorld = useCallback(
    (sx: number, sy: number): [number, number] => {
      const pad = 32;
      const wx = xDomain[0] + ((sx - pad) / (width - pad * 2)) * (xDomain[1] - xDomain[0]);
      const wy = yDomain[0] + ((height - pad - sy) / (height - pad * 2)) * (yDomain[1] - yDomain[0]);
      return [wx, wy];
    },
    [width, height, xDomain, yDomain]
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, width, height);

    // Background
    ctx.fillStyle = "#0f0f14";
    ctx.fillRect(0, 0, width, height);

    // Grid
    ctx.strokeStyle = "#1e1e2e";
    ctx.lineWidth = 1;
    const gridStep = 0.1;
    for (let gx = xDomain[0]; gx <= xDomain[1] + 1e-9; gx += gridStep) {
      const [sx] = toScreen(gx, yDomain[0]);
      ctx.beginPath();
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, height);
      ctx.stroke();
    }
    for (let gy = yDomain[0]; gy <= yDomain[1] + 1e-9; gy += gridStep) {
      const [, sy] = toScreen(xDomain[0], gy);
      ctx.beginPath();
      ctx.moveTo(0, sy);
      ctx.lineTo(width, sy);
      ctx.stroke();
    }

    // Draw each primitive
    for (const p of primitives) {
      switch (p.kind) {
        case "heatmap":
          drawHeatmap(ctx, p, toScreen);
          break;
        case "region":
          drawRegion(ctx, p, toScreen);
          break;
        case "line":
          drawLine(ctx, p, toScreen);
          break;
        case "vector":
          drawVector(ctx, p, toScreen);
          break;
        case "point":
          drawPoint(ctx, p, toScreen);
          break;
        case "text":
          drawText(ctx, p, toScreen);
          break;
      }
    }
  }, [primitives, width, height, toScreen, xDomain, yDomain]);

  const handleClick = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      if (!onCanvasClick) return;
      const rect = canvasRef.current!.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const [wx, wy] = toWorld(sx, sy);
      onCanvasClick(wx, wy);
    },
    [onCanvasClick, toWorld]
  );

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      onClick={handleClick}
      className={`cursor-crosshair ${className}`}
    />
  );
}

// ─── Primitive Drawers ─────────────────────────────────────────────────────

function drawHeatmap(
  ctx: CanvasRenderingContext2D,
  p: VizHeatmapCell,
  toScreen: (x: number, y: number) => [number, number]
) {
  const rows = p.grid.length;
  const cols = p.grid[0]?.length ?? 0;
  if (!rows || !cols) return;

  let min = Infinity, max = -Infinity;
  for (const row of p.grid) for (const v of row) { if (v < min) min = v; if (v > max) max = v; }

  const [c1, c2] = p.colorScale ?? ["#0d1b2a", "#6366f1"];

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const t = max === min ? 0 : (p.grid[r][c] - min) / (max - min);
      const wx = lerp(c / cols, p.xMin, p.xMax);
      const wy = lerp((rows - 1 - r) / rows, p.yMin, p.yMax);
      const [sx, sy] = toScreen(wx, wy);
      const [ex, ey] = toScreen(lerp((c + 1) / cols, p.xMin, p.xMax), lerp((rows - r) / rows, p.yMin, p.yMax));
      ctx.fillStyle = blendColors(c1, c2, t);
      ctx.fillRect(Math.min(sx, ex), Math.min(sy, ey), Math.abs(ex - sx) + 1, Math.abs(sy - ey) + 1);
    }
  }
}

function drawRegion(
  ctx: CanvasRenderingContext2D,
  p: VizRegion,
  toScreen: (x: number, y: number) => [number, number]
) {
  if (p.points.length < 2) return;
  ctx.beginPath();
  const [sx0, sy0] = toScreen(p.points[0].x, p.points[0].y);
  ctx.moveTo(sx0, sy0);
  for (let i = 1; i < p.points.length; i++) {
    const [sx, sy] = toScreen(p.points[i].x, p.points[i].y);
    ctx.lineTo(sx, sy);
  }
  ctx.closePath();
  ctx.fillStyle = hexAlpha(p.color ?? "#6366f1", p.opacity ?? 0.15);
  ctx.fill();
  ctx.strokeStyle = hexAlpha(p.color ?? "#6366f1", 0.5);
  ctx.lineWidth = 1;
  ctx.stroke();
}

function drawLine(
  ctx: CanvasRenderingContext2D,
  p: VizLine,
  toScreen: (x: number, y: number) => [number, number]
) {
  const [sx1, sy1] = toScreen(p.x1, p.y1);
  const [sx2, sy2] = toScreen(p.x2, p.y2);
  ctx.beginPath();
  ctx.moveTo(sx1, sy1);
  ctx.lineTo(sx2, sy2);
  ctx.strokeStyle = p.color ?? "#6366f1";
  ctx.lineWidth = p.width ?? 1.5;
  if (p.dashed) ctx.setLineDash([4, 4]);
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawVector(
  ctx: CanvasRenderingContext2D,
  p: VizVector,
  toScreen: (x: number, y: number) => [number, number]
) {
  const [sx, sy] = toScreen(p.x, p.y);
  const [ex, ey] = toScreen(p.x + p.dx, p.y + p.dy);
  ctx.beginPath();
  ctx.moveTo(sx, sy);
  ctx.lineTo(ex, ey);
  ctx.strokeStyle = p.color ?? "#f59e0b";
  ctx.lineWidth = 2;
  ctx.stroke();

  // Arrowhead
  const angle = Math.atan2(ey - sy, ex - sx);
  const arrowLen = 8;
  ctx.beginPath();
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - arrowLen * Math.cos(angle - 0.4), ey - arrowLen * Math.sin(angle - 0.4));
  ctx.lineTo(ex - arrowLen * Math.cos(angle + 0.4), ey - arrowLen * Math.sin(angle + 0.4));
  ctx.closePath();
  ctx.fillStyle = p.color ?? "#f59e0b";
  ctx.fill();
}

function drawPoint(
  ctx: CanvasRenderingContext2D,
  p: VizPoint,
  toScreen: (x: number, y: number) => [number, number]
) {
  const [sx, sy] = toScreen(p.x, p.y);
  const r = p.radius ?? 5;
  ctx.beginPath();
  ctx.arc(sx, sy, r, 0, Math.PI * 2);
  ctx.fillStyle = p.color ?? "#6366f1";
  ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,0.3)";
  ctx.lineWidth = 1;
  ctx.stroke();

  if (p.label) {
    ctx.font = "11px monospace";
    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "center";
    ctx.fillText(p.label, sx, sy - r - 4);
  }
}

function drawText(
  ctx: CanvasRenderingContext2D,
  p: VizText,
  toScreen: (x: number, y: number) => [number, number]
) {
  const [sx, sy] = toScreen(p.x, p.y);
  ctx.font = `${p.size ?? 12}px monospace`;
  ctx.fillStyle = p.color ?? "#e2e8f0";
  ctx.textAlign = p.anchor ?? "start";
  ctx.fillText(p.text, sx, sy);
}

// ─── Color Utils ───────────────────────────────────────────────────────────

function hexAlpha(hex: string, alpha: number): string {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

function blendColors(c1: string, c2: string, t: number): string {
  const r1 = parseInt(c1.slice(1, 3), 16);
  const g1 = parseInt(c1.slice(3, 5), 16);
  const b1 = parseInt(c1.slice(5, 7), 16);
  const r2 = parseInt(c2.slice(1, 3), 16);
  const g2 = parseInt(c2.slice(3, 5), 16);
  const b2 = parseInt(c2.slice(5, 7), 16);
  return `rgb(${Math.round(lerp(t, r1, r2))},${Math.round(lerp(t, g1, g2))},${Math.round(lerp(t, b1, b2))})`;
}
