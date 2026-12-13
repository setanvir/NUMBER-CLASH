import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8000'
    }
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/recharts')) return 'vendor-charts'
          if (id.includes('node_modules/d3-') || id.includes('node_modules/victory-vendor')) return 'vendor-d3'
          if (id.includes('node_modules/lucide-react')) return 'vendor-icons'
        }
      }
    }
  }
})
