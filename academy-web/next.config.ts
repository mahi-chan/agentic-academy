import type {NextConfig} from 'next'

const nextConfig: NextConfig = {
  // Shows Sanity fetches with cache HIT/MISS in the dev console.
  logging: {fetches: {fullUrl: true}},
}

export default nextConfig
