import type {NextConfig} from 'next'

const nextConfig: NextConfig = {
  // Static export: `next build` writes a plain HTML/CSS/JS site to ./out,
  // which any static host (Cloudflare, Netlify, GitHub Pages) can serve.
  output: 'export',
  trailingSlash: true,
  images: {unoptimized: true},
}

export default nextConfig
