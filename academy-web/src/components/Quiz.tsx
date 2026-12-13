'use client'

import {useState} from 'react'
import type {QuizQuestion} from '@/lib/types'

export function Quiz({questions}: {questions: QuizQuestion[]}) {
  const [picked, setPicked] = useState<Record<number, number>>({})
  const answered = Object.keys(picked).length
  const correct = questions.filter((q, i) => picked[i] === q.answer).length

  return (
    <section className="mt-12 border-t border-stone-200/70 pt-8 dark:border-stone-800">
      <div className="flex items-baseline justify-between">
        <h2 className="text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Check your understanding</h2>
        {answered > 0 && (
          <span className="text-sm text-stone-500">
            {correct} / {questions.length} correct
          </span>
        )}
      </div>
      <ol className="mt-5 space-y-5">
        {questions.map((q, i) => {
          const choice = picked[i]
          const done = choice !== undefined
          return (
            <li
              key={i}
              className="rounded-2xl border border-stone-200/70 bg-white/60 p-5 dark:border-stone-800 dark:bg-stone-900/30"
            >
              <p className="font-medium text-stone-800 dark:text-stone-100">
                {i + 1}. {q.question}
              </p>
              <div className="mt-3 grid gap-2">
                {q.options.map((opt, j) => {
                  const isRight = j === q.answer
                  const isPicked = j === choice
                  const tone = !done
                    ? 'border-stone-200 hover:border-teal-400 dark:border-stone-700'
                    : isRight
                      ? 'border-teal-500 bg-teal-50 text-teal-900 dark:bg-teal-950/40 dark:text-teal-200'
                      : isPicked
                        ? 'border-rose-400 bg-rose-50 text-rose-900 dark:bg-rose-950/30 dark:text-rose-200'
                        : 'border-stone-200 opacity-60 dark:border-stone-700'
                  return (
                    <button
                      key={j}
                      type="button"
                      disabled={done}
                      onClick={() => setPicked((p) => ({...p, [i]: j}))}
                      className={'rounded-xl border px-4 py-2.5 text-left text-sm transition ' + tone}
                    >
                      {opt}
                    </button>
                  )
                })}
              </div>
              {done && q.explanation && (
                <p className="mt-3 font-serif text-[0.98rem] leading-7 text-stone-600 dark:text-stone-400">
                  {choice === q.answer ? 'Correct. ' : 'Not quite. '}
                  {q.explanation}
                </p>
              )}
            </li>
          )
        })}
      </ol>
      {answered > 0 && (
        <button
          type="button"
          onClick={() => setPicked({})}
          className="mt-4 text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400"
        >
          Reset quiz
        </button>
      )}
    </section>
  )
}
