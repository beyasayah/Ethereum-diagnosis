"""
interpretation_agent.py -- the "agent d'interpretation" required by the cahier des charges:
takes a Stage-1-flagged, Stage-2-labelled event and asks a local LLM (Ollama, llama3.2:3b) to formulate and
explain an attack hypothesis, grounded ONLY in a small Ethereum-specific RAG corpus (your papers
in corpus/ plus attack_notes.md).

What it returns (per event):
    hypothesis   eclipse | dos_p2p | normal | uncertain
    explanation  3-5 sentences; every claim cites a numbered corpus passage, e.g. "[2]"
    evidence     [{passage, feature, observation}] -- which feature value matches which passage
    citations    [{n, source, section, excerpt}]  -- the passages the LLM actually cited
    grounded     True if the answer cites at least one retrieved passage
    fallback     True if no usable LLM answer was obtained (API down, unparseable reply)

This agent does NOT confirm anything -- it only proposes and explains a hypothesis.

-----------------------------------------------------------------------------------------
SETUP

1. Local Ollama with llama3.2:3b (no API key, nothing leaves this machine):
   install https://ollama.com/download, keep it running, and pull the model once:
       ollama pull llama3.2:3b
2. Put your corpus in ./corpus/ (.pdf, .md, .txt). The papers are your own copies -- this
   script never fetches or reproduces them.
3. The first run builds and caches a TF-IDF index (corpus/.index_cache.joblib). It is rebuilt
   automatically when files in corpus/ are added, removed or changed.

-----------------------------------------------------------------------------------------
USAGE

Standalone, against a completed run:
    python interpretation_agent.py --detections detections.csv --out hypotheses.csv

Live (dashboard):
    from interpretation_agent import interpret_event, load_or_build_index
    index = load_or_build_index("./corpus")
    hyp = interpret_event(event, feature_snapshot, index)
"""
import argparse
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None
import requests

# LLM backend: the local Ollama server, model llama3.2:3b. Nothing leaves this machine and no
# API key is needed. Ollama must be running (the desktop app, or `ollama serve`) and the model
# pulled once:  ollama pull llama3.2:3b
LLM_HOST = "http://localhost:11434"
LLM_MODEL = "llama3.2:3b"
BACKEND = "local Ollama"
TEMPERATURE = 0.2        # low: we want the same evidence to give the same answer
NUM_CTX = 8192           # prompt (~6 passages + features) is ~2k tokens; Ollama's default window is smaller
NUM_PREDICT = 700        # max tokens in a reply: a normal answer is ~200-300. Without a cap a small
                         # model in JSON mode can occasionally keep generating until the timeout.
REQUEST_TIMEOUT_S = 120  # the first call also loads the model into memory (usually < 60 s)

SYSTEM_PROMPT = ("You are a blockchain network security analyst. You answer only from the evidence "
                 "you are given and always reply with a single JSON object.")

print(f"[interpretation_agent] backend: {BACKEND} at {LLM_HOST}, model {LLM_MODEL}", flush=True)


class LLMError(RuntimeError):
    """LLM unreachable, key rejected, model missing, or a bad response."""


def _error_detail(r):
    try:
        body = r.json()
    except ValueError:
        return r.text
    return body.get("error", body) if isinstance(body, dict) else body


def check_llm(model=LLM_MODEL):
    """Fail fast with an actionable message if Ollama isn't running or the model isn't pulled."""
    try:
        r = requests.get(f"{LLM_HOST}/api/tags", timeout=10)
    except requests.RequestException as e:
        raise LLMError(f"Ollama is not reachable at {LLM_HOST} ({type(e).__name__}); "
                       f"start the Ollama app, or run: ollama serve") from None
    if r.status_code != 200:
        raise LLMError(f"Ollama returned HTTP {r.status_code} listing models: {str(_error_detail(r))[:150]}")
    names = {m.get("name") or m.get("model") for m in r.json().get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        have = ", ".join(sorted(n for n in names if n)) or "none"
        raise LLMError(f"model '{model}' is not pulled in Ollama (installed: {have}). Run: ollama pull {model}")


CORPUS_DIR = "./corpus"
INDEX_FILENAME = ".index_cache.joblib"
INDEX_VERSION = 2    # bump when chunking/indexing changes, so old caches are rebuilt
CHUNK_SIZE = 900     # max characters per chunk (packed from whole sentences)
TOP_K = 6            # how many passages go into the prompt

HYPOTHESES = ("eclipse", "dos_p2p", "normal", "uncertain")


# --------------------------------------------------------------------------------------
# Corpus loading / chunking / indexing
# --------------------------------------------------------------------------------------

def _clean(text):
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)      # re-join words hyphenated at line ends
    return re.sub(r"\s+", " ", text).strip()


def _sentences(text):
    # split after . ! ? or before a markdown bullet; good enough for papers and notes
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\s(?=- )", text)
    return [p.strip() for p in parts if p.strip()]


def _pack(sentences, size=CHUNK_SIZE):
    """Pack whole sentences into chunks of <= size chars, repeating the last sentence of a chunk
    at the start of the next one so a fact split across a boundary is still retrievable."""
    chunks, cur = [], []
    for s in sentences:
        s = s[:size]
        if cur and len(" ".join(cur)) + 1 + len(s) > size:
            chunks.append(" ".join(cur))
            cur = cur[-1:] if len(cur[-1]) < size // 3 else []
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _pdf_chunks(path, fname):
    if PdfReader is None:
        raise RuntimeError("pypdf not installed -- run: pip install pypdf")
    reader = PdfReader(path)
    title = None
    try:
        title = (reader.metadata or {}).get("/Title")
    except Exception:
        pass
    source = title.strip() if isinstance(title, str) and len(title.strip()) > 10 else fname

    pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    # drop the reference list: everything from the last "References" heading in the back half
    total = sum(len(t) for _, t in pages)
    seen, cut_at = 0, None
    for pno, t in pages:
        for m in re.finditer(r"(?m)^\s*(References|REFERENCES|Bibliography)\s*$", t):
            if seen + m.start() > total * 0.5:
                cut_at = (pno, m.start())
        seen += len(t)

    chunks = []
    for pno, t in pages:
        if cut_at and pno > cut_at[0]:
            break
        if cut_at and pno == cut_at[0]:
            t = t[:cut_at[1]]
        for c in _pack(_sentences(_clean(t))):
            if len(c) > 80:                                     # skip headers/footers/fragments
                chunks.append({"source": source, "file": fname, "section": f"p. {pno}", "text": c})
    return chunks


def _md_chunks(path, fname):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    chunks, section, buf = [], "", []

    def flush():
        if buf:
            for c in _pack(_sentences(_clean("\n".join(buf)))):
                chunks.append({"source": fname, "file": fname, "section": section, "text": c})
            buf.clear()

    for line in raw.splitlines():
        if line.startswith("#"):
            flush()
            section = line.lstrip("#").strip()
        else:
            buf.append(line)
    flush()
    return chunks


def _corpus_files(corpus_dir):
    out = []
    for fname in sorted(os.listdir(corpus_dir)):
        path = os.path.join(corpus_dir, fname)
        if fname.startswith(".") or not os.path.isfile(path):
            continue
        if fname.lower().endswith((".pdf", ".md", ".txt")):
            st = os.stat(path)
            out.append((fname, path, st.st_size, int(st.st_mtime)))
    return out


def build_index(corpus_dir=CORPUS_DIR):
    files = _corpus_files(corpus_dir)
    all_chunks = []
    for fname, path, _, _ in files:
        all_chunks.extend(_pdf_chunks(path, fname) if fname.lower().endswith(".pdf")
                          else _md_chunks(path, fname))
    if not all_chunks:
        raise RuntimeError(f"No documents found in {corpus_dir}/ -- add attack_notes.md and your paper PDFs first.")

    vectorizer = TfidfVectorizer(stop_words="english", max_features=30000, ngram_range=(1, 2),
                                 sublinear_tf=True)
    # section title is indexed too, so "Eclipse Attack -- observable symptoms" helps retrieval
    matrix = vectorizer.fit_transform([f"{c['section']} {c['text']}" for c in all_chunks])

    index = {"version": INDEX_VERSION, "files": [f[:1] + f[2:] for f in files],
             "vectorizer": vectorizer, "matrix": matrix, "chunks": all_chunks}
    cache = _index_cache_path(corpus_dir)
    joblib.dump(index, cache)
    per_file = pd.Series([c["file"] for c in all_chunks]).value_counts().to_dict()
    print(f"[interpretation_agent] indexed {len(all_chunks)} passages from {len(files)} documents "
          f"{per_file} -> {cache}")
    return index


def _index_cache_path(corpus_dir):
    # cache lives next to the corpus it indexes, not in whatever ./corpus the caller's cwd has
    return os.path.join(corpus_dir, INDEX_FILENAME)


def load_or_build_index(corpus_dir=CORPUS_DIR, force_rebuild=False):
    cache = _index_cache_path(corpus_dir)
    if not force_rebuild and os.path.exists(cache):
        try:
            index = joblib.load(cache)
            current = [f[:1] + f[2:] for f in _corpus_files(corpus_dir)]
            if index.get("version") == INDEX_VERSION and index.get("files") == current:
                return index
        except Exception:
            pass                                               # unreadable cache -> rebuild
    return build_index(corpus_dir)


# --------------------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------------------

# feature-name tokens -> words that actually appear in papers/notes, so feature names can be
# used as a retrieval query ("el_peer_new_ratio" -> "execution peer new ratio")
_FEATURE_WORDS = {
    "el": "execution", "cl": "consensus beacon", "rpc": "rpc api", "ms": "latency response time",
    "cpu": "cpu usage", "mem": "memory", "heap": "memory", "jvm": "memory", "peer": "peer peers",
    "peers": "peers", "sync": "sync synchronization", "syncing": "syncing", "lag": "lag behind head",
    "turnover": "turnover churn", "drop": "dropped disconnected", "inbound": "inbound connections",
    "outbound": "outbound connections", "block": "block", "slot": "slot", "mesh": "gossip mesh",
    "gossip": "gossip messages", "bytes": "traffic bandwidth", "in": "incoming traffic",
    "out": "outgoing traffic", "err": "errors", "error": "errors", "goroutines": "threads load",
    "txpool": "transaction pool", "p2p": "p2p network", "ingress": "incoming traffic",
    "egress": "outgoing traffic", "distance": "distance", "rate": "rate",
}

# one query per hypothesis, so the prompt always has passages describing BOTH attack patterns
# and the LLM can choose between them (or override Stage 2), not just echo the given label
_HYPOTHESIS_QUERIES = {
    "eclipse": "eclipse attack isolated node attacker controlled peers peer turnover diversity "
               "sync distance behind head is_syncing Ethereum",
    "dos_p2p": "denial of service DoS flooding p2p gossip messages traffic cpu memory latency "
               "overload Ethereum node",
}


def _feature_words(name):
    return " ".join(_FEATURE_WORDS.get(t, t) for t in re.split(r"[_\W]+", name.lower()) if t)


MAX_PER_DOCUMENT = 2  # so one short, keyword-dense file can't crowd the papers out


def retrieve_for_event(event, feature_snapshot, index, k=TOP_K):
    """Pick k passages for this event:
      - relevance = this event's own queries (its live top features + its Stage-2 label), with
        the generic per-hypothesis queries only at half weight;
      - each attack hypothesis is guaranteed its best passage, so the LLM can still argue for
        the other attack type (or override Stage 2);
      - at most MAX_PER_DOCUMENT passages per document, so the papers are actually used."""
    hyp_names = list(_HYPOTHESIS_QUERIES)
    queries = [_HYPOTHESIS_QUERIES[h] for h in hyp_names]
    own = []
    if feature_snapshot:
        own.append(" ".join(_feature_words(n) for n in feature_snapshot))
    label = event.get("stage2_label")
    if label in _HYPOTHESIS_QUERIES:
        own.append(_HYPOTHESIS_QUERIES[label] + " " + label.replace("_", " ") + " attack detection")
    sims = cosine_similarity(index["vectorizer"].transform(queries + own), index["matrix"])

    generic = sims[:len(queries)].max(axis=0)
    specific = sims[len(queries):].max(axis=0) if own else np.zeros(sims.shape[1])
    score = np.maximum(specific, 0.5 * generic)

    chunks = index["chunks"]
    chosen, per_doc = [], {}

    def take(i):
        f = chunks[i]["file"]
        if i in chosen or per_doc.get(f, 0) >= MAX_PER_DOCUMENT or score[i] <= 0:
            return False
        chosen.append(i)
        per_doc[f] = per_doc.get(f, 0) + 1
        return True

    for qi in range(len(hyp_names)):
        for i in np.argsort(sims[qi])[::-1][:5]:          # best passage for each hypothesis
            if sims[qi][i] > 0 and take(int(i)):
                break
    for i in np.argsort(score)[::-1]:
        if len(chosen) >= k:
            break
        take(int(i))
    chosen.sort(key=lambda i: -score[i])
    return [{**chunks[i], "score": float(score[i])} for i in chosen[:k]]


# --------------------------------------------------------------------------------------
# LLM call
# --------------------------------------------------------------------------------------

def call_llm(prompt, model=LLM_MODEL):
    """One chat call to the local Ollama server (format=json forces a JSON reply)."""
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": TEMPERATURE, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
    }
    try:
        r = requests.post(f"{LLM_HOST}/api/chat", json=payload, timeout=REQUEST_TIMEOUT_S)
    except requests.RequestException as e:
        raise LLMError(f"cannot reach Ollama at {LLM_HOST}: {type(e).__name__}: {e}") from None
    if r.status_code != 200:
        raise LLMError(f"Ollama returned HTTP {r.status_code}: {str(_error_detail(r))[:300]}")
    return (r.json().get("message") or {}).get("content", "")


# Older names, kept so existing callers keep working.
OllamaError = LLMError
OLLAMA_MODEL = LLM_MODEL
OLLAMA_HOST = LLM_HOST
check_ollama = check_llm
call_ollama = call_llm


# --------------------------------------------------------------------------------------
# Prompt construction + parsing
# --------------------------------------------------------------------------------------

def _build_prompt(event, feature_snapshot, passages):
    passage_text = "\n\n".join(
        f"[{n}] {p['source']}" + (f" ({p['section']})" if p.get("section") else "") + f"\n{p['text']}"
        for n, p in enumerate(passages, 1))
    feature_lines = "\n".join(f"  {k}: {v}" for k, v in feature_snapshot.items()) or "  (none)"
    conf = event.get("stage2_confidence")
    conf_txt = f"{conf:.0%}" if isinstance(conf, (int, float)) else "n/a"
    stage2_label = event.get("stage2_label", "normal")

    return f"""A monitoring system flagged an Ethereum node. Ground your reasoning primarily in
the numbered reference passages below -- they describe the known symptoms of each attack
type and are your main source of truth. Use your own general knowledge only as a fallback,
clearly marked, when the passages don't cover something the feature values raise.

DETECTION
  node: {event.get('node_name')}   client pair: {event.get('pair')}
  Stage-1 anomaly score: {event.get('stage1_score')}
  Stage-2 ML classifier label: {stage2_label} (classifier probability {conf_txt})

FEATURES MOST USED BY THE CLASSIFIER (live value vs. median of the training data)
{feature_lines}

REFERENCE PASSAGES
{passage_text}

INSTRUCTIONS
1. For each feature value above, check whether it matches a symptom described in one of the
   numbered passages. Build your hypothesis from these matches first.
2. Only if a feature value raises something none of the passages address, you may reason
   from general Ethereum/P2P knowledge instead -- mark it explicitly (passage: null). This
   should be rare, not your main mode of reasoning.
3. State your own hypothesis -- "eclipse", "dos_p2p", "normal", or "uncertain" -- and set
   "agreement_with_stage2" to "agrees", "disagrees", or "unclear".
4. Your hypothesis is advisory -- confirmation happens independently afterward. Be honest:
   say "uncertain" if the passages don't clearly match what the features show.
5. In "evidence", include ONLY your 2-3 STRONGEST matches -- the ones most clearly and
   directly supported by a passage. Do NOT include a weak or indirect match just to pad the
   list ("doesn't directly match, but..." is not evidence -- leave it out entirely).
6. "explanation" must be EXACTLY 2 sentences, no more. State each distinct point once --
   never restate the same fact in different words. Do not describe what a feature "indicates"
   beyond what the cited passage literally says about it.

Reply with ONLY this JSON object:
{{"hypothesis": "eclipse" | "dos_p2p" | "normal" | "uncertain",
  "agreement_with_stage2": "agrees" | "disagrees" | "unclear",
  "confidence": "low" | "medium" | "high",
  "explanation": "exactly 2 sentences, [n] citations",
  "evidence": [{{"passage": <n or null>, "feature": "<feature name>", "observation": "<...>"}}]}}
"""

def _extract_json(raw_text):
    """Models often wrap the JSON in ```json fences or add a sentence around it -- take the
    outermost {...} block so those replies still parse."""
    text = (raw_text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


def _normalize_hypothesis(value):
    v = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if v in HYPOTHESES:
        return v
    if v.startswith("dos") or "denial" in v or "flood" in v:
        return "dos_p2p"
    if v.startswith("eclipse"):
        return "eclipse"
    return "uncertain"


_AGREEMENT = ("agrees", "disagrees", "unclear")
_CONFIDENCE = ("low", "medium", "high")


def _parse_llm_response(raw_text, passages, stage2_label=None):
    """LLM reply -> result dict the dashboard and CLI read.
    hypothesis / llm_hypothesis   the agent's own view (normalized to HYPOTHESES)
    agreement_with_stage2         agrees | disagrees | unclear, computed from hypothesis vs Stage-2 label
    llm_stated_agreement          what the model itself claimed (often wrong on small models)
    confidence                    low | medium | high, as the model stated it
    citations / grounded          only passages that were really in the prompt
    fallback                      True when the reply could not be used at all"""
    raw_text = raw_text or ""
    try:
        parsed = json.loads(_extract_json(raw_text))
        if not isinstance(parsed, dict):
            raise ValueError("reply is not a JSON object")
    except (ValueError, TypeError):
        return {"hypothesis": "uncertain", "llm_hypothesis": "uncertain", "agreement_with_stage2": "unclear",
                "confidence": "low", "explanation": raw_text.strip()[:600], "evidence": [], "citations": [],
                "grounded": False, "parse_ok": False, "fallback": True,
                "fallback_reason": "LLM reply was not valid JSON"}

    hypothesis = _normalize_hypothesis(parsed.get("hypothesis"))
    # Agreement is a plain comparison, so the code decides it: small models often write "agrees"
    # while giving a different label. What the model claimed is kept for reference.
    stated = str(parsed.get("agreement_with_stage2") or "").strip().lower()
    stated = stated if stated in _AGREEMENT else "unclear"
    agreement = ("unclear" if not stage2_label or hypothesis == "uncertain"
                 else "agrees" if hypothesis == stage2_label else "disagrees")
    confidence = str(parsed.get("confidence") or "").strip().lower()
    confidence = confidence if confidence in _CONFIDENCE else "low"

    explanation = str(parsed.get("explanation") or "").strip()
    evidence = []
    for ev in parsed.get("evidence") or []:
        if not isinstance(ev, dict):
            continue
        try:
            n = int(str(ev.get("passage")).strip("[] "))
        except (TypeError, ValueError):
            n = None                                    # null -> general reasoning, not in corpus
        evidence.append({"passage": n if n and 1 <= n <= len(passages) else None,
                         "feature": str(ev.get("feature") or ""),
                         "observation": str(ev.get("observation") or "")})

    cited = {int(n) for n in re.findall(r"\[(\d+)\]", explanation)}
    cited |= {ev["passage"] for ev in evidence if ev["passage"]}
    cited = sorted(n for n in cited if 1 <= n <= len(passages))
    citations = [{"n": n, "source": passages[n - 1]["source"], "section": passages[n - 1].get("section", ""),
                  "excerpt": passages[n - 1]["text"][:300]} for n in cited]

    return {"hypothesis": hypothesis, "llm_hypothesis": hypothesis, "agreement_with_stage2": agreement,
            "llm_stated_agreement": stated, "confidence": confidence, "explanation": explanation, "evidence": evidence,
            "citations": citations, "grounded": bool(citations), "parse_ok": True, "fallback": False}


def _failure_reason(message):
    """Short, actionable label for the dashboard card (the full message stays in `explanation`)."""
    if "HTTP 404" in message:
        return f"model '{LLM_MODEL}' not found -- run: ollama pull {LLM_MODEL}"
    if "HTTP 5" in message:
        return "Ollama server error"
    if "timed out" in message.lower() or "timeout" in message.lower():
        return "Ollama took too long to answer"
    return "Ollama not running -- start the Ollama app"


def interpret_event(event, feature_snapshot, index):
    """
    event: dict with at least node_name, pair, stage1_score, stage2_label, stage2_confidence.
    feature_snapshot: {feature_name: value-string} -- the classifier's top features at detection
        time (e.g. "12 (training median 4)"). Keep it short (~8-10 entries).
    index: from load_or_build_index().
    Returns {hypothesis, explanation, evidence, citations, grounded, parse_ok, fallback,
             retrieved_sources}.
    """
    passages = retrieve_for_event(event, feature_snapshot, index)
    retrieved = [f"{p['source']} ({p['section']})" if p.get("section") else p["source"] for p in passages]
    prompt = _build_prompt(event, feature_snapshot, passages)

    try:
        raw = call_llm(prompt)
    except LLMError as e:
        return {"hypothesis": None, "llm_hypothesis": None, "agreement_with_stage2": "unclear",
                "confidence": None, "explanation": f"{BACKEND} call failed: {e}",
                "evidence": [], "citations": [], "grounded": False, "parse_ok": False,
                "fallback": True, "fallback_reason": _failure_reason(str(e)), "retrieved_sources": retrieved}

    result = _parse_llm_response(raw, passages, event.get("stage2_label"))
    result["retrieved_sources"] = retrieved
    return result


# --------------------------------------------------------------------------------------
# Standalone CLI
# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", required=True, help="CSV from eva_guard_pipeline.py's score-run/watch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus-dir", default=CORPUS_DIR)
    args = ap.parse_args()

    check_llm()
    index = load_or_build_index(args.corpus_dir)
    det = pd.read_csv(args.detections)
    det = det[det["stage1_anomaly"] == True].copy()
    if det.empty:
        print("no Stage-1-flagged rows in --detections, nothing to interpret")
        pd.DataFrame().to_csv(args.out, index=False)
        return

    results = []
    for _, event in det.iterrows():
        event_dict = event.to_dict()
        feature_snapshot = {
            k: v for k, v in event_dict.items()
            if k not in ("node_name", "pair", "timestamp", "label", "stage2_label") and pd.notna(v)
        }
        hyp = interpret_event(event_dict, feature_snapshot, index)
        row = {**event_dict, **{f"llm_{k}": v for k, v in hyp.items() if k not in ("evidence", "citations")}}
        row["llm_evidence"] = json.dumps(hyp["evidence"])
        row["llm_citations"] = json.dumps(hyp["citations"])
        results.append(row)
        print(f"  {event_dict.get('node_name')} @ {event_dict.get('timestamp')}: "
              f"stage2={event_dict.get('stage2_label')} -> llm={hyp['hypothesis']} "
              f"({'grounded, ' + str(len(hyp['citations'])) + ' passages' if hyp['grounded'] else 'not grounded'})")

    pd.DataFrame(results).to_csv(args.out, index=False)
    print(f"saved {len(results)} rows -> {args.out}")


if __name__ == "__main__":
    main()
