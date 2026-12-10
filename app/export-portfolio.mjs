// After `vite build --mode portfolio`: GitHub Pages has no SPA fallback, so give every client route
// its own copy of index.html, and drop the APK (the page links to the live site's copy).
import { copyFileSync, mkdirSync, rmSync } from 'node:fs'

const out = '../../portfolio/static/seismicsocal'
for (const route of ['app', 'privacy', 'health', 'quake']) {
  mkdirSync(`${out}/${route}`, { recursive: true })
  copyFileSync(`${out}/index.html`, `${out}/${route}/index.html`)
}
rmSync(`${out}/seismicsocal.apk`, { force: true })
console.log(`portfolio copy written to ${out}`)
