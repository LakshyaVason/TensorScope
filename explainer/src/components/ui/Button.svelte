<script lang="ts">
  import type { Snippet } from 'svelte';
  import type { HTMLButtonAttributes } from 'svelte/elements';

  // SDS Button: primary (brand fill), neutral (secondary surface + hairline), subtle (no chrome).
  let { variant = 'neutral', size = 'small', children, class: cls = '', ...rest }:
    { variant?: 'primary' | 'neutral' | 'subtle'; size?: 'small' | 'medium'; children: Snippet } & HTMLButtonAttributes = $props();
</script>

<button type="button" class="btn {variant} {size} {cls}" {...rest}>{@render children()}</button>

<style>
  .btn {
    --bg: var(--sds-color-background-default-secondary); --bd: var(--sds-color-border-default-default); --fg: var(--sds-color-text-default-default);
    display: inline-flex; align-items: center; justify-content: center; gap: 8px; flex: none;
    margin: 0; border: 0; border-radius: var(--r-control); cursor: pointer; white-space: nowrap; line-height: 1;
    background: var(--bg); color: var(--fg); box-shadow: inset 0 0 0 1px var(--bd);
    transition: background-color var(--dur-fast) var(--ease), box-shadow var(--dur-fast) var(--ease), color var(--dur-fast) var(--ease), transform var(--dur-fast) var(--ease);
  }
  .small { height: 32px; padding: 0 12px; font: var(--sds-font-body-small); }
  .medium { height: 40px; padding: 0 16px; font: var(--sds-font-body-base); }
  .primary { --bg: var(--sds-color-background-brand-default); --bd: var(--sds-color-border-brand-default); --fg: var(--sds-color-text-brand-on-brand); }
  .primary:hover:not(:disabled) { --bg: var(--sds-color-background-brand-hover); }
  .neutral:hover:not(:disabled) { --bg: var(--sds-color-background-default-secondary-hover); --bd: var(--sds-color-border-default-secondary); }
  .subtle { --bg: transparent; --bd: transparent; }
  .subtle:hover:not(:disabled) { --bg: var(--sds-color-background-default-default-hover); }
  .btn:active:not(:disabled) { transform: scale(0.98); }
  .btn:disabled { cursor: default; --bg: var(--sds-color-background-disabled-default); --bd: var(--sds-color-border-disabled-default); --fg: var(--sds-color-text-disabled-default); }
</style>
