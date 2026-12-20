import { defineConfig } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';

export default defineConfig({
  plugins: [svelte()],
  // chrome87 = Qt 5.15 WebEngine's Chromium, so the same bundle can be embedded later.
  build: { target: 'chrome87', chunkSizeWarningLimit: 1200, sourcemap: true },
  server: { proxy: { '/api': 'http://127.0.0.1:8765' } },
  test: { environment: 'node' },
});
