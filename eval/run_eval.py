"""Evaluation harness.  python eval/run_eval.py retrieval   (no LLM, free)
                       python eval/run_eval.py e2e         (live Claude; ~50 questions)
Golden set: eval/golden.json (questions written from a stratified random sample of real chunks, gold phrases verified present).
Relevance is phrase-based: a retrieved chunk is relevant if it contains a gold phrase, so near-duplicate chunks do not distort scoring."""
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from askshop.config import MODELS_DIR, PG_DSN, SCHEMA  # noqa: E402
from askshop.embedder import FastEmbedder  # noqa: E402
from askshop.retrieval import AUTHORITY, Retriever  # noqa: E402
from askshop.store import PgStore  # noqa: E402

TAG = os.environ.get("EVAL_TAG", "")
GOLD = json.loads(Path(os.environ.get("GOLDEN", ROOT / "eval" / "golden.json")).read_text(encoding="utf-8"))
OUT = ROOT / "eval" / "results"
OUT.mkdir(exist_ok=True)


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p / 100))] if xs else 0


def retrieval_eval():
    store, emb = PgStore(PG_DSN, schema=SCHEMA), FastEmbedder(cache_dir=MODELS_DIR)
    qs = [g for g in GOLD if g["gold"]]
    variants = {
        "keyword only": dict(mode="keyword", authority={}),
        "vector only": dict(mode="vector", authority={}),
        "hybrid (RRF)": dict(mode="hybrid", authority={}),
        "hybrid + authority": dict(mode="hybrid", authority=AUTHORITY),
    }
    rows, per_q = [], {}
    for name, cfg in variants.items():
        r = Retriever(emb, store, authority=cfg["authority"])
        h1 = h3 = h6 = 0
        rr, cov = [], []
        lat = []
        for g in qs:
            t = time.time()
            hits = r.search(g["q"], k=10, mode=cfg["mode"])
            lat.append((time.time() - t) * 1000)
            golds = [norm(x) for x in g["gold"]]
            first = None
            found = set()
            for rank, h in enumerate(hits, 1):
                t_ = norm(h.text)
                for i, gp in enumerate(golds):
                    if gp in t_:
                        found.add(i)
                        if first is None:
                            first = rank
            h1 += first == 1
            h3 += first is not None and first <= 3
            h6 += first is not None and first <= 6
            rr.append(1 / first if first else 0)
            cov.append(len([i for i in found]) / len(golds))
            per_q.setdefault(g["id"], {})[name] = first
        n = len(qs)
        rows.append({"variant": name, "hit@1": h1 / n, "hit@3": h3 / n, "hit@6": h6 / n, "MRR@10": statistics.mean(rr),
                     "gold-coverage@10": statistics.mean(cov), "latency_ms_p50": pct(lat, 50), "latency_ms_p95": pct(lat, 95)})
    (OUT / "retrieval.json").write_text(json.dumps({"n": len(qs), "rows": rows, "first_relevant_rank": per_q}, indent=1), encoding="utf-8")
    print(f"RETRIEVAL ABLATION ({len(qs)} questions with a gold source; relevant = chunk contains a gold phrase)")
    print(f"{'variant':20s} {'hit@1':>6} {'hit@3':>6} {'hit@6':>6} {'MRR@10':>7} {'gold-cov@10':>11} {'p50 ms':>7} {'p95 ms':>7}")
    for x in rows:
        print(f"{x['variant']:20s} {x['hit@1']:6.2f} {x['hit@3']:6.2f} {x['hit@6']:6.2f} {x['MRR@10']:7.3f} {x['gold-coverage@10']:11.2f} {x['latency_ms_p50']:7.0f} {x['latency_ms_p95']:7.0f}")
    misses = [(k, v) for k, v in per_q.items() if v.get("hybrid + authority") is None]
    print("hybrid+authority misses within top-10:", [k for k, _ in misses])


def _score(r, qs, mode="hybrid"):
    h1 = h3 = 0
    rr = []
    for g in qs:
        golds = [norm(x) for x in g["gold"]]
        first = next((rank for rank, h in enumerate(r.search(g["q"], k=10, mode=mode), 1) if any(gp in norm(h.text) for gp in golds)), None)
        h1 += first == 1
        h3 += first is not None and first <= 3
        rr.append(1 / first if first else 0)
    n = len(qs)
    return h1 / n, h3 / n, statistics.mean(rr)


def tune_eval():
    """Choose the keyword-leg settings on a DEV half, report them on a held-out TEST half (alternating split), so the numbers
    are not just the golden set fitted to itself. 37 questions is small: treat differences under ~0.05 as noise."""
    store, emb = PgStore(PG_DSN, schema=SCHEMA), FastEmbedder(cache_dir=MODELS_DIR)
    qs = [g for g in GOLD if g["gold"]]
    dev, test = qs[0::2], qs[1::2]
    cache = {}
    orig = Retriever._qvec
    Retriever._qvec = lambda self, q: cache.setdefault(q, orig(self, q))
    rows = [("vector only", Retriever(emb, store, authority={}), "vector")]
    for w in (0.25, 0.5, 1.0):
        for df in (None, 0.10, 0.03, 0.01):
            rows.append((f"hybrid kw_w={w} max_df={df}", Retriever(emb, store, authority={}, kw_weight=w, kw_max_df=df), "hybrid"))
    print(f"TUNING  dev n={len(dev)}  test n={len(test)}   (columns: hit@1 / hit@3 / MRR)")
    best = None
    for name, r, mode in rows:
        d, t = _score(r, dev, mode), _score(r, test, mode)
        print(f"{name:34s} DEV {d[0]:.2f}/{d[1]:.2f}/{d[2]:.3f}   TEST {t[0]:.2f}/{t[1]:.2f}/{t[2]:.3f}")
        if name != "vector only" and (best is None or d[2] > best[0]):
            best = (d[2], name, t)
    print("best hybrid on DEV by MRR:", best[1], "-> held-out TEST hit@1/hit@3/MRR", [round(x, 3) for x in best[2]])


def e2e_eval():
    from askshop.agents import Answerer, Router, Verifier
    from askshop.llm import AnthropicLLM
    from askshop.pipeline import AskMyShop, JsonlLog

    store, llm = PgStore(PG_DSN, schema=SCHEMA), AnthropicLLM()
    logdir = ROOT / "eval" / "results" / f"e2e_logs{TAG}"
    app = AskMyShop(Router(llm, store.products()), Retriever(FastEmbedder(cache_dir=MODELS_DIR), store), Answerer(llm), Verifier(llm),
                    JsonlLog(logdir / "audit.jsonl"), JsonlLog(logdir / "escalations.jsonl"), use_judge=not os.environ.get("NOJUDGE"))
    chunk_text = {}

    def text_of(cid):
        if cid not in chunk_text:
            chunk_text[cid] = norm(store._conn.execute(f"SELECT text FROM {store.schema}.chunks WHERE chunk_id=%s", (cid,)).fetchone()[0])
        return chunk_text[cid]

    results = []
    for i, g in enumerate(GOLD, 1):
        r = app.ask(g["q"])
        ans = norm(r.answer)
        keys_ok = ((any if g.get("any") else all)(norm(k) in ans for k in g["keys"])) if g["keys"] else None
        cite_ok = None
        if g["gold"] and r.citations:
            cite_ok = any(norm(gp) in text_of(c["chunk_id"]) for c in r.citations for gp in g["gold"])
        results.append({"id": g["id"], "cat": g["cat"], "q": g["q"], "status": r.status, "keys_ok": keys_ok, "cite_gold": cite_ok,
                        "reasons": r.reasons[:3], "answer": r.answer[:400], "lat": r.latency.get("total", 0),
                        "tin": r.tokens["in"], "tout": r.tokens["out"], "conflicts": r.conflicts})
        print(f"[{i:02d}/{len(GOLD)}] {g['id']} {r.status:12s} keys={keys_ok} cite_gold={cite_ok} {r.latency.get('total', 0):.1f}s", flush=True)
    (OUT / f"e2e{TAG}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    summarize(results)


def summarize(res):
    def cat(c):
        return [x for x in res if x["cat"] == c]
    ans = cat("answerable") + cat("multi_doc")
    ok_ans = [x for x in ans if x["status"] in ("answered", "conflict")]
    correct = [x for x in ok_ans if x["keys_ok"]]
    wrong = [x for x in ok_ans if not x["keys_ok"]]
    print("\n=== END-TO-END (live) ===")
    print(f"answerable + multi-doc: {len(ans)} questions")
    print(f"  answered (not abstained)      : {len(ok_ans)}/{len(ans)}  false-abstain rate {(len(ans) - len(ok_ans)) / len(ans):.0%}")
    print(f"  correct (all answer keys)     : {len(correct)}/{len(ans)} = {len(correct) / len(ans):.0%}  (of answered: {len(correct) / max(len(ok_ans), 1):.0%})")
    print(f"  answered but missing keys     : {len(wrong)}  <- wrong or incomplete answers shown to the user")
    cg = [x for x in ok_ans if x["cite_gold"] is not None]
    print(f"  cites the gold source         : {sum(1 for x in cg if x['cite_gold'])}/{len(cg)}")
    for c, good in (("unanswerable", ("abstained", "out_of_scope")), ("out_of_scope", ("out_of_scope",))):
        xs = cat(c)
        hit = sum(1 for x in xs if x["status"] in good)
        halluc = sum(1 for x in xs if x["status"] in ("answered", "conflict"))
        print(f"{c}: correct refusal {hit}/{len(xs)}; answered anyway (hallucination risk) {halluc}")
    xs = cat("conflict_trap")
    print(f"conflict traps: status ok {sum(1 for x in xs if x['status'] in ('answered', 'conflict'))}/{len(xs)}; keys ok {sum(1 for x in xs if x['keys_ok'])}/{len(xs)}; flagged conflict {sum(1 for x in xs if x['status'] == 'conflict')}")
    lat = [x["lat"] for x in res if x["status"] != "out_of_scope"]
    print(f"latency s (excl. out-of-scope): p50 {pct(lat, 50):.1f} p95 {pct(lat, 95):.1f} max {max(lat):.1f}")
    print(f"tokens per question: in p50 {pct([x['tin'] for x in res], 50)} p95 {pct([x['tin'] for x in res], 95)}; out p50 {pct([x['tout'] for x in res], 50)} p95 {pct([x['tout'] for x in res], 95)}; total in {sum(x['tin'] for x in res)} out {sum(x['tout'] for x in res)}")
    print("escalated (abstain/conflict):", sum(1 for x in res if x["status"] in ("abstained", "conflict")), "of", len(res))
    print("\nFAILURES / SURPRISES:")
    for x in res:
        bad = ((x["cat"] in ("answerable", "multi_doc", "conflict_trap")) and (x["status"] == "abstained" or x["keys_ok"] is False)) or \
              (x["cat"] in ("unanswerable", "out_of_scope") and x["status"] in ("answered", "conflict"))
        if bad:
            print(f"  {x['id']} [{x['status']}] keys_ok={x['keys_ok']} reasons={x['reasons']}\n     Q: {x['q']}\n     A: {x['answer'][:220]}")


def rerank_eval():
    from askshop.retrieval import CrossEncoderReranker
    store, emb = PgStore(PG_DSN, schema=SCHEMA), FastEmbedder(cache_dir=MODELS_DIR)
    rer = CrossEncoderReranker(cache_dir=MODELS_DIR)
    qs = [g for g in GOLD if g["gold"]]
    dev, test = qs[0::2], qs[1::2]
    cache = {}
    orig = Retriever._qvec
    Retriever._qvec = lambda self, q: cache.setdefault(q, orig(self, q))
    cfgs = [("vector only", Retriever(emb, store), "vector"),
            ("hybrid (defaults)", Retriever(emb, store), "hybrid"),
            ("vector + rerank(30)", Retriever(emb, store, reranker=rer), "vector"),
            ("hybrid + rerank(30)", Retriever(emb, store, reranker=rer), "hybrid"),
            ("hybrid + rerank(15)", Retriever(emb, store, reranker=rer, rerank_top=15), "hybrid")]
    print("RERANK ABLATION (hit@1 / hit@3 / MRR@10)")
    for name, r, mode in cfgs:
        t = time.time()
        d, te, al = _score(r, dev, mode), _score(r, test, mode), None
        ms = (time.time() - t) * 1000 / (len(dev) + len(test))
        allq = _score(r, qs, mode)
        print(f"{name:24s} DEV {d[0]:.2f}/{d[1]:.2f}/{d[2]:.3f}  TEST {te[0]:.2f}/{te[1]:.2f}/{te[2]:.3f}  ALL {allq[0]:.2f}/{allq[1]:.2f}/{allq[2]:.3f}  ~{ms:.0f} ms/query")


def rescore():
    """Re-score saved results against the CURRENT golden files (no LLM calls). Used after correcting golden-set errors."""
    for tag, resf, goldf in (("DEV", "e2e.json", "golden.json"), ("HOLDOUT", "e2e_holdout.json", "golden_holdout.json")):
        G = {g["id"]: g for g in json.loads((ROOT / "eval" / goldf).read_text(encoding="utf-8"))}
        res = json.loads((OUT / resf).read_text(encoding="utf-8"))
        for x in res:
            g = G[x["id"]]
            if g["keys"]:
                fn = any if g.get("any") else all
                x["keys_ok"] = fn(norm(k) in norm(x["answer"]) for k in g["keys"])
        print(f"##### {tag} (rescored)")
        summarize(res)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    (retrieval_eval if sys.argv[1:] == ["retrieval"] else rescore if sys.argv[1:] == ["rescore"] else tune_eval if sys.argv[1:] == ["tune"] else rerank_eval if sys.argv[1:] == ["rerank"] else e2e_eval if sys.argv[1:] == ["e2e"] else (lambda: print(__doc__)))()
