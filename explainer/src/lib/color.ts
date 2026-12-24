// Scientific scales. Diverging: centred on zero, symmetric clamp stated in the legend.
// Sequential: for non-negative attention weights. Mid colours follow the theme surface.
type RGB = [number, number, number];
const hex = (h: string): RGB => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16)) as RGB;
const mix = (a: RGB, b: RGB, t: number): RGB => [0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * t)) as RGB;
const css = (c: RGB) => `rgb(${c[0]},${c[1]},${c[2]})`;

// Amber (--sel) is the selection cursor only, so no data scale may approach it:
// diverging is blue/rose, weights are a cool cyan "phosphor" ramp.
const PAL = {
  // mids match --card (SDS background-default: white / gray-900) so a zero cell reads as blank card
  dark: { neg: hex('#4f9de8'), pos: hex('#e0697d'), mid: hex('#1e1e1e'), seq0: hex('#1e1e1e'), seq1: hex('#8fd8ec') },
  light: { neg: hex('#1f5aa8'), pos: hex('#b0334f'), mid: hex('#ffffff'), seq0: hex('#ffffff'), seq1: hex('#0a5f78') },
};

export function diverging(theme: 'dark' | 'light', v: number, range: number): string {
  const p = PAL[theme];
  if (!Number.isFinite(v)) return css(p.mid);
  const t = Math.max(-1, Math.min(1, v / range));
  // sqrt easing keeps small magnitudes visible without changing sign or order
  const e = Math.sqrt(Math.abs(t));
  return css(mix(p.mid, t < 0 ? p.neg : p.pos, e));
}

export function sequential(theme: 'dark' | 'light', v: number, max = 1): string {
  const p = PAL[theme];
  return css(mix(p.seq0, p.seq1, Math.sqrt(Math.max(0, Math.min(1, v / max)))));
}

export function gradientCss(theme: 'dark' | 'light', kind: 'div' | 'seq'): string {
  const stops = Array.from({ length: 11 }, (_, k) => {
    const x = k / 10;
    return kind === 'div' ? diverging(theme, x * 2 - 1, 1) : sequential(theme, x);
  });
  return `linear-gradient(90deg, ${stops.join(',')})`;
}
