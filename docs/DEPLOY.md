# Deploying the demo

## Fastest: a temporary public link from your own computer (5 minutes)

After you have indexed the corpus and your `.env` is filled in:

```bash
DEMO_SHARE=1 python app.py            # Windows PowerShell: $env:DEMO_SHARE=1; python app.py
```

The terminal prints a `https://<random>.gradio.live` link that works for about 72 hours, while
your computer stays on and the command keeps running. Good for sending to a reviewer this week.
Anyone with the link spends your API quota, so keep the `DEMO_*` limits on (see below).
For a permanent link, use the Hugging Face Space below.

# Permanent: Hugging Face Spaces (free)

The demo is `app.py` (Gradio) behind a rate limiter, packaged as a Docker Space. A visitor's
question costs you one embedding call and one LLM call, so the keys live in Space secrets and
the limits in `DEMO_*` variables protect them.

## Before you start

1. Corpus downloaded, ingested and indexed, and the evaluation run (see the README run steps).
2. `results/RESULTS.md` exists (`answerlab report`), so the Evaluation tab is not empty.
3. A free account at huggingface.co and `git lfs` installed (`git lfs install`).

## Build and push

```bash
python scripts/build_space.py --spec small-500      # writes dist/space/ (pick your best spec)
```

Create a new Space on huggingface.co: **SDK = Docker**, visibility Public. Then:

```bash
cd dist/space
git init && git lfs install
git remote add space https://huggingface.co/spaces/<your-user>/answerlab
git add . && git commit -m "Deploy AnswerLab demo"
git push space HEAD:main
```

`build_space.py` writes a `.gitattributes` that puts the vector index in Git LFS. Edit
`README.md` in `dist/space` (or `deploy/space/README.md` before building) to add your GitHub link.

## Secrets and variables (Space → Settings)

| Kind | Name | Value |
| --- | --- | --- |
| Secret | `ANSWERLAB_EMBEDDING_API_KEY` | your embedding provider key |
| Secret | `ANSWERLAB_LLM_API_KEY` | your LLM provider key |
| Variable | `ANSWERLAB_EMBEDDING_BASE_URL`, `ANSWERLAB_EMBEDDING_MODEL` | **the same ones you indexed with** |
| Variable | `ANSWERLAB_EMBEDDING_QUERY_INPUT_TYPE`, `..._PASSAGE_INPUT_TYPE` | as in your `.env` |
| Variable | `ANSWERLAB_LLM_BASE_URL`, `ANSWERLAB_LLM_MODEL` | a hosted endpoint (not localhost) |
| Variable | `DEMO_PER_VISITOR_HOURLY` / `DEMO_DAILY_CAP` | e.g. `10` / `200` |

The embedding model must match the index: the index records which model built it and refuses
to be queried with another. Do not put keys in the repo or in Variables (Variables are public).

## Check it

Open the Space URL, ask the example questions, and check three things: a normal question
cites passages, the out-of-scope example gets the "documents do not contain enough
information" message, and the Evaluation tab shows your table. Then spend your daily cap once
on purpose to confirm the limit message appears.

## Costs and failure modes

- Free provider tiers rate-limit: a burst of visitors shows the generic "Something went wrong"
  message. Lower `DEMO_DAILY_CAP` rather than raising it.
- Free Spaces sleep when idle; the first visit after a pause takes about a minute.
- Re-indexing locally changes the index: rebuild and re-push, or the Space serves the old one.
