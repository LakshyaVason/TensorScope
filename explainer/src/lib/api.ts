export type Token = { id: number; text: string | null; role: 'special' | 'template' | 'user' | 'generated' | 'unknown' };
export type RunInfo = { key: string; db: string; id: number; created: string; prompt: string; response: string; model: string; schema: number };
export type Summary = {
  key: string; prompt: string; response: string;
  prompt_tokens: Token[]; generated_tokens: Token[];
  dims: { layers: number; hidden: number; heads: number; kv_heads: number; head_dim: number; q_width: number; kv_width: number; prompt_len: number; vocab: number | null };
  architecture: { available: boolean; reason?: string; model_type?: string; qk_norm?: boolean; norm_class?: string; mlp_modules?: string[]; hidden_act?: string; rms_norm_eps?: number; rope_theta?: number; intermediate_size?: number };
  verification: Record<string, unknown>;
  has_logits: boolean;
  trace: { step: number; id: number; logit: number; attested: boolean; top: { id: number; token: string; logit: number }[] }[];
};
export type Operation = { id: string; label: string; title: string; enters: string; does: string; leaves: string; why: string; next: string; tex: string; vars: [string, string][]; deeper: string; tensors: string[]; tier: string };
export type Content = { operations: Operation[]; evidence: Record<string, { label: string; text: string }> };

/** A slice of one stored tensor, exactly as the server read it (float32, no casting). */
export type Slice = { data: Float32Array; shape: number[]; source: number[]; spec: TensorSpec };
export type TensorSpec = { run: string; phase: 'prefill' | 'generated'; layer: number; name: string; sel: string };

async function json<T>(url: string): Promise<T> {
  const r = await fetch(url);
  const body = await r.json();
  if (!r.ok) throw new Error(body.error ?? r.statusText);
  return body as T;
}

export const getRuns = () => json<RunInfo[]>('/api/runs');
export const getSummary = (key: string) => json<Summary>(`/api/runs/${key}`);
export const getContent = () => json<Content>('/api/content');

const cache = new Map<string, Promise<Slice>>();

export function specUrl(s: TensorSpec): string {
  const q = new URLSearchParams({ phase: s.phase, layer: String(s.layer), name: s.name, sel: s.sel });
  return `/api/runs/${s.run}/tensor?${q}`;
}

/** Cached by URL: the stored capture is immutable, so a slice never goes stale. */
export function getSlice(spec: TensorSpec): Promise<Slice> {
  const url = specUrl(spec);
  let p = cache.get(url);
  if (!p) {
    p = fetch(url).then(async (r) => {
      if (!r.ok) throw new Error((await r.json()).error ?? r.statusText);
      return { data: new Float32Array(await r.arrayBuffer()), shape: JSON.parse(r.headers.get('X-Shape')!), source: JSON.parse(r.headers.get('X-Source-Shape')!), spec };
    });
    p.catch(() => cache.delete(url));
    cache.set(url, p);
    if (cache.size > 600) cache.delete(cache.keys().next().value!);
  }
  return p;
}
