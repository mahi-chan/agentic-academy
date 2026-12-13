import {getDigests} from '@/lib/content'
import {DigestCard} from '@/components/DigestCard'

export const metadata = {title: 'Daily digest'}

export default function DigestIndex() {
  const digests = getDigests()
  return (
    <div className="animate-in">
      <h1 className="text-3xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Daily digest</h1>
      <p className="mt-2 max-w-2xl font-serif text-lg leading-8 text-stone-600 dark:text-stone-400">
        What changed in tech today, one repo worth your time, and productivity tools with setup and usage steps.
        Published every night after 11 PM (Dhaka time).
      </p>
      {digests.length === 0 ? (
        <p className="mt-8 rounded-2xl border border-dashed border-stone-300 p-10 text-center text-sm text-stone-500 dark:border-stone-700">
          The first digest arrives tonight after 11 PM.
        </p>
      ) : (
        <div className="mt-8 space-y-4">
          {digests.map((d, i) => (
            <DigestCard key={d.date} digest={d} featured={i === 0} />
          ))}
        </div>
      )}
    </div>
  )
}
