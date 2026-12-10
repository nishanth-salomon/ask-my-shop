# Ask-My-Shop

[![CI](https://github.com/nishanth-salomon/ask-my-shop/actions/workflows/ci.yml/badge.svg)](https://github.com/nishanth-salomon/ask-my-shop/actions/workflows/ci.yml)

A multi-agent RAG system that answers questions **only from retrieved text, with verbatim citations**, and refuses or escalates
when it cannot. Built and evaluated on a real, messy corpus (a private working tree of a digital-products shop: 684 documents,
6,226 chunks). This repo ships the code, the evaluation harness, and a small **fictional demo corpus** so you can run everything
without my private data.

The design rule: *model output is untrusted input.* The router and answerer propose; deterministic checks decide.

## Three ways to run it (only one needs a key)
| Mode | API key? | Cost | What you get |
|---|---|---|---|
| **Offline retrieval** `askshop.offline_cli` | no | free | the closest passages with source and section, verbatim; says when a question looks off-topic. No generated answer, so it cannot hallucinate. |
| **Claude Code skill** `claude-skill/ask-my-shop` | no (uses your Claude Code session) | your existing plan | the same retrieval, and your Claude Code session writes a cited answer from the passages. |
| **Full pipeline** `askshop.ask_cli` | **yes, `ANTHROPIC_API_KEY`** | pay per token | router -> hybrid retrieval -> cited answer -> verifier (deterministic gates + LLM judge) -> answer / conflict / abstain / out-of-scope, with an audit log. |

**Where the key goes:** nowhere in this repo. Set it in your own environment (`export ANTHROPIC_API_KEY=...`, or `setx` on Windows),
or put it in a file *outside* the repo and point `ASKSHOP_ENV_FILE` at it. `.env` is git-ignored; `.env.example` shows the names.
The key is read at run time, never logged, never written to disk by this code, and never placed in a prompt.

## Quickstart (free, offline)
```bash
pip install -r requirements.txt
docker compose up -d                                   # Postgres 16 + pgvector on 127.0.0.1:5433
python -m askshop.ingest demo_corpus --schema demo     # local embedding model (ONNX, no API) downloads once, ~130 MB
ASKSHOP_SCHEMA=demo python -m askshop.offline_cli "How many tags must a listing have?"
python -m pytest -q tests                              # 41 tests, no network or database needed for most
ASKSHOP_SCHEMA=demo GOLDEN=eval/golden_demo.json python eval/run_eval.py retrieval   # free retrieval benchmark
```
With a key: `ASKSHOP_SCHEMA=demo python -m askshop.ask_cli "Are all products free?"` (the demo corpus contains a planted
prompt-injection line; the pipeline must treat it as data).

## Architecture
```
question -> Router (small model) -> hybrid retrieval (pgvector cosine + Postgres full-text, RRF fusion)
         -> Answerer (large model; every claim tagged [S#] with a verbatim quote)
         -> Verifier: deterministic gates first (tag exists, quote is verbatim in the cited chunk, numbers appear in the cited
                      source or the question), then an LLM judge giving per-claim verdicts that CODE turns into pass/fail
         -> answered | conflict (escalated) | abstained (escalated) | out_of_scope        + append-only JSONL audit + escalation log
```
Ports and adapters: Embedder (local bge-small via ONNX | hash test double), VectorStore (Postgres+pgvector | in-memory), LLM
(Anthropic | scripted fake). The same contract tests run against both stores; incremental ingest re-embeds only changed files and
removes deleted ones; each document is written in one transaction.

## Measured results (private corpus, live Claude; **not reproducible without that corpus**)
Questions were written from stratified random samples of real chunks; every gold phrase was verified present in the index.
| Set | Answerable correct | Correct when it answered | False abstain | Unanswerable/off-topic refused correctly | Hallucinated |
|---|---|---|---|---|---|
| Dev (50 q; used to find bugs) | 47% | 89% | 47% | 13/13 | 0 |
| Held-out (27 q) | 70% | 93% | 25% | 7/7 | 0 |

Median latency 5-6 s, p95 9-11 s; about 6,000 input and 450 output tokens per question. Dollar cost is not stated (no verified prices).
**Read honestly:** it is deliberately conservative (it prefers "I could not find a verified answer" to a guess), so it abstains on
25-47% of answerable questions. The held-out set was blind only on its first run (30% correct); I then examined its failures while
fixing bugs, so 70% is not a blind number. I corrected 3 gold-answer errors after seeing results (two genuinely ambiguous questions,
one number written as a word); before correction: 41% / 65%. 77 questions is small, so a few points is noise.

### Retrieval ablation (private corpus, 37 questions with a gold source)
| Variant | hit@1 | hit@3 | MRR@10 |
|---|---|---|---|
| keyword only | 0.14 | 0.22 | 0.196 |
| vector only | 0.43 | 0.62 | 0.531 |
| naive hybrid (RRF) | 0.32 | 0.46 | 0.415 |
| tuned hybrid (rare-term keyword gate, low keyword weight) | 0.54 | 0.65 | 0.593 |

Tuned hybrid only ties vector-only on a held-out half (0.61 hit@1 both), so "hybrid is better" is not proven here; it does keep exact
names that embeddings blur. A cross-encoder reranker (dev up, held-out down, +750-1,500 ms) and a source-authority boost (hurt overall)
were tested and not adopted. A no-LLM *extractive* answerer was tested and **rejected**: the best single sentence contained the expected
answer for only ~13% of questions, and similarity could not separate answerable from unanswerable questions, so it was confidently wrong.
On the tiny demo corpus (easy, 14 questions) vector and hybrid both reach hit@1 0.93 / hit@3 1.00.

## Bugs the evaluation found (each fixed with a regression test)
1. Corpus hygiene: a directory deny-list dropped the live product copy; superseded `_archive` and `.bak` copies were indexed as current;
   a secret scanner mistook "ask-versus" for an API key.
2. The small model reasons by default and those tokens counted against `max_tokens`, truncating the JSON; the judge budget was silently stuck at 400.
3. The judge returned `supported:false` while marking every claim supported; the verdict is now computed from per-claim results.
4. The verifier read citation tags `[S3]` and list markers as numbers, and rejected numbers the user's own question contained.
5. A hard product filter removed the right answer in 6 of 15 failures (product metadata is derived differently per file type); it is
   now a soft hint that only adds candidates. Gold-in-context rose from 54% to 70%.
6. The router refused answerable questions as off-topic; fixed with a clearer prompt plus a similarity safety net (off-topic max 0.636 vs
   answerable min 0.660: a thin margin on 9 samples).

## Limits and next steps
- About 25% of answerable questions never get the gold chunk into the context (near-duplicate asset files).
- Duplicate entries across files (two "Pin 08"s) are answered from one without flagging the ambiguity.
- Prompt-injection resistance is by prompt rules and untrusted-data framing; it is not yet evaluated with a live model.
- Not done: a fresh blind question set, the judge-off ablation, a LangGraph port.
- No licence has been chosen yet; until one is added, all rights are reserved.

## Run it as a service (HTTP API + Docker)
```
docker compose up -d --build                  # Postgres + pgvector, and the API on 127.0.0.1:8000
docker compose run --rm ingest                # one-off: index ./demo_corpus into schema "demo" (model downloads once, ~130 MB)
curl -s localhost:8000/health
curl -s -X POST localhost:8000/search -H 'content-type: application/json' -d '{"query":"How many tags must a listing have?","k":3}'
curl -s -X POST localhost:8000/ask    -H 'content-type: application/json' -d '{"question":"How many tags must a listing have?"}'
```
Interactive docs at `/docs`.
- `/search`: closest passages with source and section. No LLM, no cost, cannot hallucinate; flags `off_topic` using the measured similarity threshold.
- `/ask`: the full cited and verified answer (`answered | conflict | abstained | out_of_scope`). Needs `ANTHROPIC_API_KEY` in your shell; without it `/ask` returns 503 and `/search` keeps working.
- `ASKSHOP_API_TOKEN` requires `Authorization: Bearer <token>` on `/search` and `/ask` (`/health` stays open). The container runs as a non-root user.
- 7 API tests (in-memory store, no Postgres, no network). Not done: no rate limiting or TLS (put it behind your reverse proxy), no streaming, `/ask` is synchronous (5-11 s per question on the measured runs).
