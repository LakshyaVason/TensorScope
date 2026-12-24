<script lang="ts">
  import type { Snippet } from 'svelte';

  // Anchored panel. `trigger` renders the control (it should set aria-expanded/aria-controls={id});
  // `hover` also opens it while the pointer is over the anchor.
  let { open = $bindable(false), id, trigger, children, placement = 'bottom-start', hover = false }:
    { open?: boolean; id: string; trigger: Snippet; children: Snippet; placement?: 'bottom-start' | 'top-end'; hover?: boolean } = $props();
  let hovered = $state(false);
</script>

<span class="anchor" role="presentation" onmouseenter={() => hover && (hovered = true)} onmouseleave={() => (hovered = false)}>
  {@render trigger()}
  {#if open || hovered}
    <div {id} class="pop {placement}">{@render children()}</div>
  {/if}
</span>

<style>
  .anchor { position: relative; display: inline-flex; }
  .pop {
    position: absolute; z-index: 40; padding: 16px; min-width: 200px;
    background: var(--sds-color-background-default-default); color: var(--sds-color-text-default-default);
    border-radius: var(--r-control); box-shadow: inset 0 0 0 1px var(--sds-color-border-default-default), var(--shadow-3);
    animation: rise var(--dur-slow) var(--ease) both;
  }
  .bottom-start { top: calc(100% + 8px); left: 0; }
  .top-end { bottom: calc(100% + 8px); right: 0; }
  /* Invisible bridge over the 8px gap so hover-opened panels survive the pointer crossing it. */
  .pop::before { content: ''; position: absolute; left: 0; right: 0; height: 8px; }
  .bottom-start::before { top: -8px; }
  .top-end::before { bottom: -8px; }
  @keyframes rise { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
</style>
