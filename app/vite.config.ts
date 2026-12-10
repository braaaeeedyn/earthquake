import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// base: './' keeps asset paths relative so the same build works both at a web
// root and inside the Capacitor Android WebView. `--mode portfolio` (npm run build:portfolio) builds
// the copy served at braedynthompson.com/seismicsocal/ straight into the portfolio repo.
export default defineConfig(({ mode }) => ({
  base: mode === 'portfolio' ? '/seismicsocal/' : './',
  build: mode === 'portfolio' ? { outDir: '../../portfolio/static/seismicsocal', emptyOutDir: true } : {},
  plugins: [react()],
  // /api/* -> the stdlib near-me backend (scripts/server.py) so the browser has no CORS fuss.
  server: { port: 3000, strictPort: true, proxy: { '/api': 'http://localhost:8000' } },
}))
