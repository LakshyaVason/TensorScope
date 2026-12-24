<script lang="ts">
  import type { Snippet } from 'svelte';

  // Hover/focus label. The wrapped control keeps its own aria-label; this is visual only.
  let { text, placement = 'bottom', children }: { text: string; placement?: 'top' | 'bottom'; children: Snippet } = $props();
</script>

<span class="tt">
  {@render children()}
  <span class="tip {placement}" aria-hidden="true">{text}</span>
</span>

<style>
  .tt { position: relative; display: inline-flex; }
  .tip {
    position: absolute; left: 50%; z-index: 30; pointer-events: none; white-space: nowrap;
    padding: 4px 8px; border-radius: var(--r-control); background: var(--sds-color-background-brand-default); color: var(--sds-color-text-brand-on-brand);
    font: var(--sds-font-body-small); box-shadow: var(--shadow-2);
    opacity: 0; transform: translate(-50%, 4px);
    transition: opacity var(--dur-slow) var(--ease), transform var(--dur-slow) var(--ease);
  }
  .bottom { top: calc(100% + 8px); }
  .top { bottom: calc(100% + 8px); }
  /* Delay on show only, so sweeping the mouse across a row of buttons doesn't flash every tip. */
  .tt:hover > .tip, .tt:focus-within > .tip { opacity: 1; transform: translate(-50%, 0); transition-delay: 300ms; }
  .tt:has(:focus-visible) > .tip { transition-delay: 0ms; }
</style>
