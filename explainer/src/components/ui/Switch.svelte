<script lang="ts">
  import type { Snippet } from 'svelte';
  import type { HTMLInputAttributes } from 'svelte/elements';

  // SDS Switch over a native checkbox with role=switch; children is the visible label.
  let { checked = $bindable(false), children, ...rest }: { checked?: boolean; children?: Snippet } & Omit<HTMLInputAttributes, 'type' | 'checked'> = $props();
</script>

<label class="sw">
  <input type="checkbox" role="switch" bind:checked {...rest} />
  <span class="track" aria-hidden="true"><span class="knob"></span></span>
  {#if children}<span class="lbl">{@render children()}</span>{/if}
</label>

<style>
  .sw { display: inline-flex; align-items: center; gap: 8px; height: 32px; cursor: pointer; color: var(--sds-color-text-default-default); font: var(--sds-font-body-small); }
  input { position: absolute; opacity: 0; width: 1px; height: 1px; margin: 0; pointer-events: none; }
  .track { position: relative; width: 40px; height: 24px; flex: none; border-radius: var(--r-full);
    background: var(--sds-color-background-default-secondary); box-shadow: inset 0 0 0 1px var(--sds-color-border-default-default);
    transition: background-color var(--dur-fast) var(--ease), box-shadow var(--dur-fast) var(--ease); }
  .knob { position: absolute; left: 4px; top: 4px; width: 16px; height: 16px; border-radius: 50%; background: var(--sds-color-icon-default-secondary);
    transition: transform var(--dur-slow) var(--ease), background-color var(--dur-fast) var(--ease); }
  .sw:hover .track { background: var(--sds-color-background-default-secondary-hover); }
  .sw:active .knob { transform: scale(0.9); }
  input:checked + .track { background: var(--sds-color-background-brand-default); box-shadow: inset 0 0 0 1px var(--sds-color-background-brand-default); }
  input:checked + .track .knob { background: var(--sds-color-icon-brand-on-brand); transform: translateX(16px); }
  .sw:hover input:checked + .track { background: var(--sds-color-background-brand-hover); }
  input:focus-visible + .track { outline: var(--focus-ring-size) solid var(--focus-ring-color); outline-offset: 2px; }
  input:disabled + .track { background: var(--sds-color-background-disabled-default); }
</style>
