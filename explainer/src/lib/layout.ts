// Fisheye layout of the decoder-layer diagram. Columns follow the order of computation,
// lanes are Q / K / V / residual stream. Focusing a node grows its columns and lanes;
// every other node keeps its relative place, so orientation survives every transition.
export type Rect = { x: number; y: number; w: number; h: number };
export type NodeId = 'embed' | 'norm' | 'qkv' | 'rope' | 'scores' | 'softmax' | 'weighted' | 'heads' | 'add_attn' | 'mlp' | 'layer_out' | 'stack';

export const NODES: Record<NodeId, { col: number; lanes: [number, number] }> = {
  embed: { col: 0, lanes: [3, 3] },
  norm: { col: 1, lanes: [0, 2] },
  qkv: { col: 2, lanes: [0, 2] },
  rope: { col: 3, lanes: [0, 2] },
  scores: { col: 4, lanes: [0, 1] },
  softmax: { col: 5, lanes: [0, 1] },
  weighted: { col: 6, lanes: [0, 2] },
  heads: { col: 7, lanes: [0, 2] },
  add_attn: { col: 8, lanes: [3, 3] },
  mlp: { col: 9, lanes: [0, 2] },
  layer_out: { col: 10, lanes: [3, 3] },
  stack: { col: 11, lanes: [0, 3] },
};
export const ORDER: NodeId[] = ['embed', 'norm', 'qkv', 'rope', 'scores', 'softmax', 'weighted', 'heads', 'add_attn', 'mlp', 'layer_out'];

// Unfocused blocks are drawn at their content size, centred in their cell, so the
// edges (the dataflow) carry the structure instead of a grid of cards. [maxW, maxH] at
// the reference canvas (1366x768); they grow with the canvas. Infinity keeps the full
// cell: qkv / rope are labelled lanes, not boxes, and their Q/K/V lanes must line up
// with the edges. weighted gets a Softmax-sized box so its not-retained slot is readable.
export const CAP: Record<NodeId, [number, number]> = {
  embed: [132, 96], norm: [124, 112], qkv: [150, Infinity], rope: [140, Infinity],
  scores: [176, 160], softmax: [176, 160], weighted: [176, 160], heads: [176, 180],
  add_attn: [28, 28], mlp: [124, 104], layer_out: [132, 96], stack: [Infinity, Infinity],
};

// the residual lane only has to hold the embedding / layer-out boxes, so it is the shortest
const COL_W = [1, 1, 0.95, 0.95, 1.05, 1.05, 1.05, 1.2, 0.4, 0.95, 1, 0.45]; // wide enough for the Inter titles at 1366
const LANE_H = [1, 1, 1, 0.8];
const REF_W = 1000, REF_H = 560; // the figure canvas at 1366x768: CAP scale 1
const TOP = 48; // overview: room above the lanes for the shape labels of short edges
// overview: extra [left, right] inset on blocks joined by horizontal edges, so every such
// run is >= 24px (6px cell gap + 18px of insets) and reads as a line, not a stub
const INSET: Partial<Record<NodeId, [number, number]>> = {
  norm: [0, 9], qkv: [9, 9], rope: [9, 9], scores: [9, 9], softmax: [9, 9], weighted: [9, 9], heads: [9, 0],
};

function grow(base: number[], pick: (k: number) => boolean, frac: number): number[] {
  const inS = base.reduce((a, w, k) => a + (pick(k) ? w : 0), 0);
  const rest = base.reduce((a, w, k) => a + (pick(k) ? 0 : w), 0);
  if (!inS || !rest) return base;
  const f = (frac * rest) / ((1 - frac) * inS);
  return base.map((w, k) => (pick(k) ? w * f : w));
}

function edges(weights: number[], start: number, size: number): number[] {
  const tot = weights.reduce((a, b) => a + b, 0);
  const out = [start];
  for (const w of weights) out.push(out[out.length - 1] + (w / tot) * size);
  return out;
}

export function layout(width: number, height: number, focus: NodeId | null, inspect: boolean) {
  const pad = 8, gap = 6;
  let cw = COL_W, lh = LANE_H;
  if (focus && focus !== 'stack') {
    const n = NODES[focus];
    cw = grow(COL_W, (k) => k === n.col, inspect ? 0.8 : 0.6);
    lh = grow(LANE_H, (k) => k >= n.lanes[0] && k <= n.lanes[1], inspect ? 0.93 : 0.84);
  }
  const xs = edges(cw, pad, width - 2 * pad);
  const top = focus ? pad : TOP;
  const ys = edges(lh, top, height - top - pad);
  // the figure fills the canvas: blocks scale with whichever dimension is tighter
  const k = Math.max(1, Math.min(width / REF_W, height / REF_H));
  const rects = {} as Record<NodeId, Rect>;
  for (const [id, n] of Object.entries(NODES) as [NodeId, (typeof NODES)[NodeId]][]) {
    const [il, ir] = (!focus && INSET[id]) || [0, 0];
    const x0 = xs[n.col] + gap / 2 + il, x1 = xs[n.col + 1] - gap / 2 - ir;
    // lane-3 nodes (on the residual spine) are drawn as a band through the lane centre
    const y0 = ys[n.lanes[0]] + gap / 2, y1 = ys[n.lanes[1] + 1] - gap / 2;
    let w = Math.max(4, x1 - x0), h = Math.max(4, y1 - y0);
    let x = x0, y = y0;
    if (id !== focus) {
      const sc = id === 'add_attn' ? 1 : k;
      const nw = Math.min(w, CAP[id][0] * sc), nh = Math.min(h, CAP[id][1] * sc);
      x += (w - nw) / 2; y += (h - nh) / 2; w = nw; h = nh;
    }
    rects[id] = { x, y, w, h };
  }
  const laneMid = [0, 1, 2, 3].map((l) => (ys[l] + ys[l + 1]) / 2);
  return { rects, laneMid };
}
