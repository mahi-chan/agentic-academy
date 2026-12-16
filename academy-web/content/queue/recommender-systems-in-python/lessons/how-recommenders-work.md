---
title: "How recommender systems work"
type: concept
estimatedMinutes: 35
objectives:
  - "Describe the two-stage design of retrieval followed by ranking, and why large systems use it"
  - "Tell explicit feedback from implicit feedback, and say what a missing interaction does and does not mean"
  - "Explain the long tail, popularity bias and feedback loops, and why they shape every later choice"
resources:
  - title: "Recommendation systems course"
    url: "https://developers.google.com/machine-learning/recommendation"
    type: course
    source: "Google for Developers"
    note: "A short course on candidate generation, scoring and re-ranking, with the same vocabulary as this lesson."
  - title: "Deep Neural Networks for YouTube Recommendations"
    url: "https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/"
    type: paper
    source: "Covington, Adams and Sargin, RecSys 2016"
    note: "The paper that made the two-stage retrieval and ranking design widely known."
videos:
  - youtubeId: "v90un9ALRzw"
    title: "Content-based filtering & collaborative filtering (Building recommendation systems with TensorFlow)"
    channel: "TensorFlow"
quiz:
  - question: "A reader has not opened a book in your app. What does that tell you?"
    options:
      - "Very little: they may dislike it, or they may never have seen it"
      - "They dislike it, so it is a negative example"
      - "They will like it, because they have not tried it"
    answer: 0
    explanation: "With implicit feedback a missing interaction is unknown, not negative. Models for implicit data treat it as weak evidence, which is why ALS uses confidence weights and BPR samples negatives."
  - question: "Why do large services split recommendation into retrieval and ranking?"
    options:
      - "A cheap model narrows millions of items to a few hundred, so an expensive model can score only those"
      - "Two models are always more accurate than one"
      - "Ranking models cannot use item features"
    answer: 0
    explanation: "Scoring every item with a heavy model for every request is too slow. Retrieval keeps recall high at low cost; ranking spends compute where it changes the order the person sees."
---

## What a recommender is for

A recommender chooses which few items, out of many, to show one person right now. A bookshop app has
thousands of books and room for ten on the home screen. A music service has millions of songs and
needs the next one. The job is the same: rank the catalogue for this person, and show the top.

In this course you build the recommender for ShelfWise, a reading app with 1,200 books and 3,000
readers. You start with the simplest thing that works, measure it honestly, and add one idea at a
time: neighbours, matrix factorisation, learned ranking, content, a two-tower model and a re-ranking
stage. Each step has to beat the one before it on the same test, or you learn why it did not.

## Explicit and implicit feedback

Some products ask for ratings. A five-star rating is **explicit feedback**: the person tells you how
much they liked something. Most products have far more **implicit feedback**: clicks, plays, reads,
purchases, time spent. ShelfWise records one row each time a reader starts a book.

Implicit data is plentiful but lopsided. You see what people did, not what they disliked. A book a
reader never opened might be one they would hate, or one they never saw. So a missing cell in the
reader-by-book table is not a zero; it is unknown. Every model in this course handles that in its
own way: item neighbours only use co-reads, ALS gives missing cells low confidence, BPR assumes a
read book should outrank a random one, and the two-tower model treats other books in the same batch
as likely, not certain, negatives.

## Collaborative filtering and content

There are two broad sources of signal. **Collaborative filtering** uses behaviour alone: readers who
read the same books are similar, and books read by the same readers are similar. It needs no
knowledge of what a book is about, and it finds patterns no one wrote down. Its weakness is new
items and new people: with no behaviour there is nothing to compare.

**Content-based** methods use what the item is: genre, author, description, price. A new book has
content from the day it is listed, so content can recommend it at once. Content alone tends to be
narrow and obvious, though: it recommends more of the same author. Most production systems are
**hybrids** that use both, and module 5 builds one.

## Retrieval, then ranking

Scoring every item for every request is affordable with 1,200 books. With 10 million it is not. Large
systems split the work into stages:

1. **Retrieval** (candidate generation) picks a few hundred plausible items quickly, often from
   several sources: similar items, a factorisation model, a two-tower model, what is trending.
2. **Ranking** scores those candidates with a richer model that can use many features, and sorts them.
3. **Re-ranking** applies rules and goals that a single score misses: no two books by the same
   author in a row, a slot for new releases, enough variety, items that are out of stock removed.

ShelfWise is small enough that you could score everything, but you will build the stages anyway in
module 6, because the ideas carry over unchanged to large catalogues.

## The long tail and popularity bias

Interest is uneven. In ShelfWise the top 10% of books get about a third of all reads, and a long
tail of books are each read a handful of times. Recommending the most popular books is a strong and
cheap baseline, and you will see it beaten by a wide margin only because readers here have clear
tastes.

Popularity also leaks into models. Popular books appear in more training examples, so models learn
to score them higher, and a model can look accurate while showing everyone the same twenty books.
That is why this course reports **coverage** (how much of the catalogue appears in anyone's top ten)
and the average popularity rank of what is shown, next to accuracy.

## Feedback loops

A recommender changes the data it learns from. Books it shows get read more; books it hides get
read less; next month's model is trained on reads that the last model caused. Left alone, this loop
narrows what people see and makes popular items more popular. Teams counter it with exploration
(showing some items to learn about them), slots for new items, diversity in re-ranking, and by
testing changes on real traffic rather than trusting offline numbers alone. Module 6 covers all
of these.

## Offline and online evaluation

You will measure models **offline**: hide the most recent weeks of reads, recommend from what came
before, and count how many hidden reads appear in the top ten. Offline tests are fast and repeatable,
and they catch most bad ideas. They cannot tell you how people react to something they were never
shown, so the final judge of a recommender is an **online** A/B test, where real readers see the new
shelf and you compare what they do. The last lesson plans and reads one.

## How the course is built

Every script in this course was run, and the numbers in the lessons are the real output. The data
comes from a script with a fixed seed, so you will get the same numbers. Readers in the generated
data have hidden tastes over genres and authors, book choice depends on taste and popularity, and
some books are released late in the year, which gives you a real cold-start problem to solve.

Keep one folder for the whole course. Every later script imports helpers from earlier ones, so by the
end you have a small, complete recommender codebase.
