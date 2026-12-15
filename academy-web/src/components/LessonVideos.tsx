import type {Video} from '@/lib/types'

// Tutorial videos for a lesson. Uses YouTube's privacy-enhanced embed host so
// nothing loads from youtube.com until the learner presses play.
export function LessonVideos({videos}: {videos: Video[]}) {
  if (!videos.length) return null
  return (
    <section className="mt-6" aria-label="Video tutorials">
      <p className="text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
        {videos.length > 1 ? 'Watch: video tutorials' : 'Watch: video tutorial'}
      </p>
      <div className={'mt-3 grid gap-4 ' + (videos.length > 1 ? 'sm:grid-cols-2' : '')}>
        {videos.map((v) => (
          <figure
            key={v.youtubeId}
            className="overflow-hidden rounded-2xl border border-stone-200/70 bg-white/60 dark:border-stone-800 dark:bg-stone-900/30"
          >
            <div className="relative aspect-video w-full bg-stone-900">
              <iframe
                className="absolute inset-0 h-full w-full"
                src={'https://www.youtube-nocookie.com/embed/' + v.youtubeId}
                title={v.title}
                loading="lazy"
                allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
                referrerPolicy="strict-origin-when-cross-origin"
                allowFullScreen
              />
            </div>
            <figcaption className="px-4 py-3">
              <a
                href={'https://www.youtube.com/watch?v=' + v.youtubeId}
                target="_blank"
                rel="noopener noreferrer"
                className="text-sm font-medium text-stone-800 hover:text-teal-700 dark:text-stone-100 dark:hover:text-teal-400"
              >
                {v.title}
              </a>
              <p className="mt-0.5 text-xs text-stone-500">
                {v.channel}
                {v.minutes ? ' · ' + v.minutes + ' min' : ''}
              </p>
              {v.note && <p className="mt-1.5 font-serif text-sm leading-6 text-stone-600 dark:text-stone-400">{v.note}</p>}
            </figcaption>
          </figure>
        ))}
      </div>
    </section>
  )
}
