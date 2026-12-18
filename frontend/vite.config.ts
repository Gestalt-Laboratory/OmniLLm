import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  // Relative asset URLs: the same build works at the root and under the Plataforma's `/omnillm/`.
  base: './',
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:7860',
      '/micro-harness': 'http://127.0.0.1:7860',
      '/ws': {
        target: 'ws://127.0.0.1:7860',
        ws: true,
      },
    },
  },
})
