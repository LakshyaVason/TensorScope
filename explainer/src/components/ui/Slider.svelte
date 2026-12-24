<script lang="ts">
  import type { HTMLInputAttributes } from 'svelte/elements';

  // SDS Slider over a native range input; the track left of the thumb is filled.
  let { value = $bindable(0), min = 0, max = 100, class: cls = '', ...rest }:
    { value?: number; min?: number; max?: number } & Omit<HTMLInputAttributes, 'value' | 'min' | 'max' | 'type'> = $props();
  const fill = $derived(max > min ? ((value - min) / (max - min)) * 100 : 0);
</script>

<input type="range" class="sl {cls}" {min} {max} bind:value style:--fill="{fill}%" {...rest} />

<style>
  .sl { -webkit-appearance: none; appearance: none; height: 32px; margin: 0; background: transparent; cursor: pointer;
    --track: var(--sds-color-background-default-secondary-hover); --on: var(--sds-color-background-brand-default); }
  .sl::-webkit-slider-runnable-track { height: 8px; border-radius: var(--r-full);
    background: linear-gradient(to right, var(--on) var(--fill), var(--track) var(--fill)); }
  .sl::-moz-range-track { height: 8px; border-radius: var(--r-full); background: var(--track); }
  .sl::-moz-range-progress { height: 8px; border-radius: var(--r-full); background: var(--on); }
  .sl::-webkit-slider-thumb { -webkit-appearance: none; width: 16px; height: 16px; margin-top: -4px; border-radius: 50%;
    background: var(--on); box-shadow: 0 0 0 2px var(--sds-color-background-default-default), var(--shadow-1);
    transition: transform var(--dur-fast) var(--ease), box-shadow var(--dur-fast) var(--ease); }
  .sl::-moz-range-thumb { width: 16px; height: 16px; border: 0; border-radius: 50%; background: var(--on);
    box-shadow: 0 0 0 2px var(--sds-color-background-default-default), var(--shadow-1); transition: transform var(--dur-fast) var(--ease); }
  .sl:hover::-webkit-slider-thumb { transform: scale(1.15); }
  .sl:hover::-moz-range-thumb { transform: scale(1.15); }
  .sl:active::-webkit-slider-thumb { transform: scale(0.98); }
  .sl:focus-visible { outline: none; }
  .sl:focus-visible::-webkit-slider-thumb { box-shadow: 0 0 0 2px var(--sds-color-background-default-default), 0 0 0 4px var(--focus-ring-color); }
  .sl:focus-visible::-moz-range-thumb { box-shadow: 0 0 0 2px var(--sds-color-background-default-default), 0 0 0 4px var(--focus-ring-color); }
  .sl:disabled { cursor: default; --on: var(--sds-color-background-disabled-default); }
</style>
