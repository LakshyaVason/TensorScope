import { getSlice, type Slice, type TensorSpec } from './api';

/** Reactive slice loader. A response for a selection that has since changed is
 *  dropped (the effect's cleanup flips `live`), so stale data never overwrites new. */
export function useSlice(spec: () => TensorSpec | null) {
  const s = $state({ value: null as Slice | null, error: '', loading: false });
  $effect(() => {
    const sp = spec();
    s.error = ''; // an old failure says nothing about the new selection
    if (!sp) { s.value = null; return; }
    let live = true;
    s.loading = true;
    getSlice(sp).then(
      (v) => { if (live) { s.value = v; s.error = ''; s.loading = false; } },
      (e) => { if (live) { s.error = String(e?.message ?? e); s.loading = false; } },
    );
    return () => { live = false; };
  });
  return s;
}
