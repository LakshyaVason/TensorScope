<script lang="ts">
  import { ICONS, type IconName } from '../../lib/icons';

  // Decorative by default; pass label when the icon is the only content of its control.
  let { name, size = 16, label }: { name: IconName; size?: number; label?: string } = $props();
</script>

<svg
  class="icon"
  width={size}
  height={size}
  viewBox="0 0 16 16"
  fill="none"
  stroke="currentColor"
  stroke-width="1.5"
  stroke-linecap="round"
  stroke-linejoin="round"
  aria-hidden={label ? undefined : 'true'}
  aria-label={label}
  role={label ? 'img' : undefined}
  focusable="false"
>
  {#each ICONS[name] as d}<path {d} />{/each}
</svg>

<style>
  .icon { display: inline-block; flex: none; vertical-align: middle; }
</style>
