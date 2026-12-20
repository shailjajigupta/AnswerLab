# What failed and why

> One page. Everything in square brackets is yours to fill from your own run: delete this
> note and every placeholder before submitting. Do not keep a sentence you cannot trace to
> `results/` or to a saved answer.

**Setup.** [N] documents ([source, licence]), [chunks] chunks at [chunk size]. Embeddings:
[model]. Answerer: [model]. Judge: [model], agreement with my hand labels [x]% (Cohen's
kappa [y], on [n] claims; `answerlab calibrate --score`). [M] questions: [a] answerable,
[u] unanswerable, all reviewed by hand.

**Headline numbers** (best configuration, [spec], K=[k]; full table in `results/RESULTS.md`):
Hit@K [..], faithfulness by judge [..], hallucinated answers [..]%, abstained on unanswerable
[..]%. The model answered [..]% of the questions correctly with no retrieval at all
(`answerlab closed-book`), so [..] questions cannot test retrieval and are [kept / removed].

## Failures, ranked by how many cases they cost

Take the counts from `answerlab failures`. For each of the 3 or 4 largest buckets write the
same four lines, with a case id the reader can look up in `results/runs/`:

### 1. [bucket, e.g. retrieval_miss] ([n] of [N] cases)
- **What happened.** [case id, the question, what was retrieved instead].
- **Why.** [root cause you verified by reading the chunks: the answer sat in a table the PDF
  extractor flattened / it straddled a chunk boundary / a near-duplicate passage in another
  document outranked it]. [Evidence: the retrieved text or rank.]
- **What I tried.** [change] → [metric before] → [metric after].
- **What is still broken.** [honest residue].

### 2. [bucket] ...
### 3. [bucket] ...

## A failure of the measurement itself

[One paragraph. Where was the *metric* wrong rather than the system? Examples to look for:
citation coverage rated an answer 1.0 while the judge found a hallucinated claim; token F1
punished a correct paraphrase; the judge was lenient on [kind of claim]. Show the case.]

## What I would do next

[Two or three items, each tied to a bucket above, e.g. "table-aware extraction: it would
remove [k] of the [n] retrieval misses".]
