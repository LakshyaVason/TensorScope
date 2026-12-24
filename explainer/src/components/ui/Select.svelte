<script lang="ts">
  import type { Snippet } from 'svelte';
  import type { HTMLSelectAttributes } from 'svelte/elements';
  import Icon from './Icon.svelte';

  // SDS Select over a native <select> (keeps native keyboard + a11y); children are the <option>s.
  let { value = $bindable(), children, class: cls = '', ...rest }: { children: Snippet } & HTMLSelectAttributes = $props();
</script>

<span class="sel {cls}">
  <select bind:value {...rest}>{@render children()}</select>
  <span class="chev"><Icon name="chevron-down" /></span>
</span>

<style>
  .sel { position: relative; display: inline-flex; min-width: 0; max-width: 100%; color: var(--sds-color-icon-default-default); }
  select {
    appearance: none; -webkit-appearance: none; width: 100%; min-width: 0; height: 32px; margin: 0; padding: 0 32px 0 12px;
    font: var(--sds-font-body-small); color: var(--sds-color-text-default-default); cursor: pointer;
    background: var(--sds-color-background-default-default); border-radius: var(--r-control); text-overflow: ellipsis;
    box-shadow: inset 0 0 0 1px var(--sds-color-border-default-default);
    transition: background-color var(--dur-fast) var(--ease), box-shadow var(--dur-fast) var(--ease);
  }
  select:hover:not(:disabled) { background-color: var(--sds-color-background-default-default-hover); box-shadow: inset 0 0 0 1px var(--sds-color-border-default-secondary); }
  select:disabled { cursor: default; background: var(--sds-color-background-disabled-default); color: var(--sds-color-text-disabled-default); }
  .chev { position: absolute; right: 10px; top: 50%; transform: translateY(-50%); pointer-events: none; display: inline-flex;
    transition: transform var(--dur-fast) var(--ease); }
  .sel:hover .chev { transform: translateY(calc(-50% + 1px)); }
</style>
