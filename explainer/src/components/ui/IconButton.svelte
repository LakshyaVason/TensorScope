<script lang="ts">
  import type { HTMLButtonAttributes } from 'svelte/elements';
  import type { IconName } from '../../lib/icons';
  import Icon from './Icon.svelte';
  import Tooltip from './Tooltip.svelte';

  // SDS IconButton: round, subtle by default; `label` is both the accessible name and the tooltip.
  let { icon, label, variant = 'subtle', tip = 'bottom', ...rest }:
    { icon: IconName; label: string; variant?: 'subtle' | 'neutral'; tip?: 'top' | 'bottom' } & HTMLButtonAttributes = $props();
</script>

<Tooltip text={label} placement={tip}>
  <button type="button" class="ib {variant}" aria-label={label} {...rest}><Icon name={icon} /></button>
</Tooltip>

<style>
  .ib {
    --bg: transparent; --bd: transparent;
    display: inline-grid; place-items: center; width: 32px; height: 32px; flex: none; margin: 0; padding: 0; border: 0; cursor: pointer;
    border-radius: var(--r-full); background: var(--bg); color: var(--sds-color-icon-default-default); box-shadow: inset 0 0 0 1px var(--bd);
    transition: background-color var(--dur-fast) var(--ease), box-shadow var(--dur-fast) var(--ease), color var(--dur-fast) var(--ease), transform var(--dur-fast) var(--ease);
  }
  .neutral { --bg: var(--sds-color-background-default-default); --bd: var(--sds-color-border-default-default); }
  .ib:hover:not(:disabled) { --bg: var(--sds-color-background-default-default-hover); }
  .neutral:hover:not(:disabled) { --bd: var(--sds-color-border-default-secondary); }
  .ib:active:not(:disabled) { transform: scale(0.98); }
  .ib[aria-expanded='true'], .ib[aria-pressed='true'] { --bg: var(--sds-color-background-default-secondary-hover); }
  .ib:disabled { cursor: default; color: var(--sds-color-icon-disabled-default); }
</style>
