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
// edges (the dataflow) carry the structure instead of a grid of cards. [maxW, maxH];
// Infinity keeps the full cell (Q/K/V lanes must line up with their edges).
const CAP: Record<NodeId, [number, number]> = {
  embed: [140, 120], norm: [130, 120], qkv: [150, Infinity], rope: [150, Infinity],
  scores: [190, 230], softmax: [190, 230], weighted: [180, Infinity], heads: [180, 320],
  add_attn: [30, 30], mlp: [140, 120], layer_out: [140, 120], stack: [Infinity, Infinity],
};

const COL_W = [1, 0.9, 1, 1, 1.1, 1.1, 1.1, 1.1, 0.42, 0.95, 0.9, 0.5];
const LANE_H = [1, 1, 1, 1.15];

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
  const ys = edges(lh, pad, height - 2 * pad);
  const rects = {} as Record<NodeId, Rect>;
  for (const [id, n] of Object.entries(NODES) as [NodeId, (typeof NODES)[NodeId]][]) {
    const x0 = xs[n.col] + gap / 2, x1 = xs[n.col + 1] - gap / 2;
    // lane-3 nodes (on the residual spine) are drawn as a band through the lane centre
    const y0 = ys[n.lanes[0]] + gap / 2, y1 = ys[n.lanes[1] + 1] - gap / 2;
    let w = Math.max(4, x1 - x0), h = Math.max(4, y1 - y0);
    let x = x0, y = y0;
    if (id !== focus) {
      const [cw0, ch0] = CAP[id];
      const nw = Math.min(w, cw0), nh = Math.min(h, ch0);
      x += (w - nw) / 2; y += (h - nh) / 2; w = nw; h = nh;
    }
    rects[id] = { x, y, w, h };
  }
  const laneMid = [0, 1, 2, 3].map((l) => (ys[l] + ys[l + 1]) / 2);
  return { rects, laneMid, colX: xs };
}
