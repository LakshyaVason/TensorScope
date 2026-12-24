<script lang="ts" generics="T extends string">
  import type { IconName } from '../../lib/icons';
  import Icon from './Icon.svelte';

  // SDS Tab row used as a segmented choice (no panels), so items are toggle buttons with aria-pressed.
  let { items, value = $bindable(), label }: { items: { value: T; label: string; icon?: IconName }[]; value: T; label: string } = $props();
</script>

<div class="tabs" role="group" aria-label={label}>
  {#each items as it}
    <button type="button" class="tab" aria-pressed={value === it.value} onclick={() => (value = it.value)}>
      {#if it.icon}<Icon name={it.icon} />{/if}{it.label}
    </button>
  {/each}
</div>

<style>
  .tabs { display: inline-flex; }
  .tab {
    display: inline-flex; align-items: center; gap: 4px; height: 32px; padding: 0 12px; margin: 0; border: 0; cursor: pointer;
    background: transparent; color: var(--sds-color-text-default-secondary); font: var(--sds-font-body-small);
    border-radius: var(--r-4) var(--r-4) 0 0; box-shadow: inset 0 -1px 0 var(--sds-color-border-default-default);
    transition: color var(--dur-fast) var(--ease), background-color var(--dur-fast) var(--ease), box-shadow var(--dur-fast) var(--ease);
  }
  .tab:hover:not([aria-pressed='true']) { background: var(--sds-color-background-default-default-hover); color: var(--sds-color-text-default-default); }
  .tab[aria-pressed='true'] { color: var(--sds-color-text-default-default); box-shadow: inset 0 -2px 0 var(--sds-color-border-default-secondary); }
</style>
