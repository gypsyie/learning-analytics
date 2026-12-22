"""Retrieval-augmented study assistant that runs without a vector database.

Pipeline: ingest (Markdown, text, PDF) -> section-aware chunking -> hybrid index
(TF-IDF keyword match + latent semantic analysis embeddings) -> top-k retrieval
with a grounding threshold -> answer with citations. The answer is written by
Gemini when a key is available, otherwise it is extracted word for word from
the retrieved passages, so it can never contain ungrounded content.
"""
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from . import llm

STOP = set(ENGLISH_STOP_WORDS)
MIN_SCORE = 0.14          # below this the assistant says it found nothing
SPARSE_WEIGHT = 0.6       # weight of keyword match in the hybrid score


# ------------------------------- ingestion ---------------------------------
@dataclass
class Chunk:
    id: int
    source: str
    section: str
    text: str
    page: int | None = None


def read_file(name, data: bytes):
    """Return a list of (page_number or None, text)."""
    suffix = Path(name).suffix.lower()
    if suffix in {".md", ".txt", ".markdown"}:
        return [(None, data.decode("utf-8", errors="ignore"))]
    if suffix == ".pdf":
        try:
            from io import BytesIO
            from pypdf import PdfReader
        except ImportError as err:
            raise RuntimeError("PDF support needs the pypdf package (pip install pypdf).") from err
        reader = PdfReader(BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    raise ValueError(f"Unsupported file type: {suffix}")


def _sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text, source, page=None, max_chars=800, start_id=0):
    """Split by headings, then pack sentences up to max_chars with one sentence of overlap."""
    default_heading = Path(source).stem.replace("_", " ").title()
    sections, heading, lines = [], default_heading, []
    for line in text.splitlines():
        if re.match(r"^#{1,4}\s+", line):
            sections.append((heading, lines))
            heading, lines = re.sub(r"^#{1,4}\s+", "", line).strip(), []
        else:
            lines.append(line)
    sections.append((heading, lines))

    pieces = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        sentences = []
        for para in re.split(r"\n\s*\n", body):
            para = re.sub(r"\s*\n\s*", " ", para).strip()
            if para:
                sentences.extend(_sentences(para))
        current, size = [], 0
        for sentence in sentences:
            if size + len(sentence) > max_chars and current:
                pieces.append((heading, " ".join(current)))
                current = current[-1:]
                size = len(current[0])
            current.append(sentence)
            size += len(sentence) + 1
        if current:
            pieces.append((heading, " ".join(current)))
    return [Chunk(start_id + i, source, h, t, page) for i, (h, t) in enumerate(pieces)]


def build_chunks(files):
    """files: list of (name, bytes). Returns list of Chunk."""
    chunks = []
    for name, data in files:
        for page, text in read_file(name, data):
            chunks.extend(chunk_text(text, name, page, start_id=len(chunks)))
    return chunks


def load_knowledge_base(directory):
    files = [(p.name, p.read_bytes()) for p in sorted(Path(directory).glob("*"))
             if p.suffix.lower() in {".md", ".txt", ".pdf"}]
    return build_chunks(files)


# ---------------------------------- index ----------------------------------
def stem(word):
    """Light suffix stripping so solve, solved and solving match each other."""
    for suffix in ("ations", "ation", "ings", "ing", "edly", "ed", "ies", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if word.endswith("e") and len(word) >= 4:
        word = word[:-1]
    return word


def analyzer(text):
    """Stemmed unigrams plus bigrams. Bigrams are built before stop words are removed, so a
    phrase like "break even" stays a phrase even though "even" is a stop word."""
    raw = re.findall(r"[a-z][a-z0-9]+", text.lower())
    unigrams = [stem(t) for t in raw if t not in STOP]
    bigrams = [f"{stem(a)}_{stem(b)}" for a, b in zip(raw, raw[1:]) if not (a in STOP and b in STOP)]
    return unigrams + bigrams


class HybridIndex:
    def __init__(self, chunks, sparse_weight=SPARSE_WEIGHT, n_components=96):
        if not chunks:
            raise ValueError("No documents to index.")
        self.chunks = chunks
        self.sparse_weight = sparse_weight
        texts = [f"{c.section}. {c.text}" for c in chunks]
        self.vectorizer = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True)
        self.tfidf = self.vectorizer.fit_transform(texts)
        k = max(2, min(n_components, self.tfidf.shape[0] - 1, self.tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0)
        self.dense = normalize(self.svd.fit_transform(self.tfidf))
        self.idf = dict(zip(self.vectorizer.get_feature_names_out(), self.vectorizer.idf_))
        self.max_idf = max(self.idf.values())
        self.doc_freq = Counter()
        self.source_words = {}
        for c, t in zip(chunks, texts):
            words = {w for w in re.findall(r"[a-z]{5,}", t.lower()) if w not in STOP}
            self.doc_freq.update(words)
            self.source_words.setdefault(c.source, set()).update(words)

    def scores(self, query):
        q = self.vectorizer.transform([query])
        if q.nnz == 0:
            return np.zeros(len(self.chunks)), np.zeros(len(self.chunks))
        sparse = (self.tfidf @ q.T).toarray().ravel()
        qd = normalize(self.svd.transform(q))
        dense = (self.dense @ qd.T).ravel()
        return sparse, np.clip(dense, 0, None)

    def coverage(self, query):
        """How much of the question the materials know about.

        Returns (idf weighted share of known words, fraction of unknown words).
        A question about something the materials never mention has many unknown words."""
        tokens = [t for t in analyzer(query) if "_" not in t]
        if not tokens:
            return 0.0, 1.0
        known = [t for t in tokens if t in self.idf]
        unknown = len(tokens) - len(known)
        k = sum(self.idf[t] for t in known)
        u = unknown * self.max_idf
        return (k / (k + u) if (k + u) else 0.0), unknown / len(tokens)

    def confidence(self, query, top_score):
        cov, unknown_fraction = self.coverage(query)
        if top_score >= 0.25 and cov >= 0.6 and unknown_fraction < 0.3:
            return "high"
        return "low"

    def search(self, query, k=4):
        sparse, dense = self.scores(query)
        hybrid = self.sparse_weight * sparse + (1 - self.sparse_weight) * dense
        order = np.argsort(-hybrid)[:k]
        return [{"chunk": self.chunks[i], "score": float(hybrid[i]),
                 "keyword": float(sparse[i]), "semantic": float(dense[i])} for i in order]


# --------------------------------- answers ---------------------------------
def retrieval_query(question, history):
    """Short follow-up questions borrow the previous user question for context."""
    if len(question.split()) < 5 and history:
        previous = [m["content"] for m in history if m["role"] == "user"]
        if previous:
            return f"{previous[-1]} {question}"
    return question


def clean_md(text):
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"^\s*(?:[-+]|\d+[.)])\s+", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


def answer_extractive(index, question, hits, max_sentences=4):
    """Pick the sentences that best answer the question, in the passages' own words."""
    q = index.vectorizer.transform([question])
    candidates = []
    for rank, hit in enumerate(hits, start=1):
        for position, sentence in enumerate(_sentences(clean_md(hit["chunk"].text))):
            if len(sentence.split()) < 4:
                continue
            s = index.vectorizer.transform([sentence])
            sim = float((s @ q.T).toarray()[0, 0]) if q.nnz and s.nnz else 0.0
            # Weaker passages must show sentence-level evidence before they add anything.
            if rank > 1 and sim < 0.25:
                continue
            # Mix sentence-level overlap with how well the whole passage matched, so useful
            # sentences that do not repeat the question's words are still considered.
            score = 0.5 * sim + 0.5 * hit["score"] - 0.02 * rank
            candidates.append((score, rank, position, sentence))
    candidates.sort(reverse=True)
    best = candidates[0][0] if candidates else 0.0
    floor = max(0.04, 0.45 * best)
    picked, seen = [], set()
    for score, rank, position, sentence in candidates:
        if sentence in seen or score < floor:
            continue
        seen.add(sentence)
        picked.append((rank, position, sentence))
        if len(picked) == max_sentences:
            break
    picked.sort(key=lambda x: (x[0], x[1]))  # passage order, then original sentence order
    return "\n\n".join(f"{sentence} [{rank}]" for rank, _, sentence in picked)


SYSTEM_PROMPT = (
    "You are a study assistant for secondary school students. Answer using ONLY the numbered "
    "course passages provided. Cite the passages you use as [1], [2] and so on after each claim. "
    "If the passages do not contain the answer, reply exactly: I could not find this in the "
    "course materials. Keep answers clear and short, and show worked steps for calculations. "
    "Do not use outside knowledge."
)


def answer_llm(question, hits, history, api_key, model, student=None):
    passages = "\n\n".join(f"[{i}] ({h['chunk'].source}, {h['chunk'].section})\n{clean_md(h['chunk'].text)}"
                            for i, h in enumerate(hits, start=1))
    recent = "\n".join(f"{m['role'].title()}: {m['content']}" for m in history[-4:])
    profile = f"Student context (use only to tailor the advice):\n{student}\n\n" if student else ""
    prompt = (f"{profile}Course passages:\n{passages}\n\nRecent conversation:\n{recent or '(none)'}"
              f"\n\nQuestion: {question}")
    return llm.generate(api_key, model, SYSTEM_PROMPT, prompt)


def respond(index, question, history, api_key=None, model=llm.DEFAULT_MODEL, k=4, student=None):
    """Return dict(answer, sources, mode, note, confidence)."""
    query = retrieval_query(question, history)
    hits = index.search(query, k=k)
    if not hits or hits[0]["score"] < MIN_SCORE or hits[0]["keyword"] <= 0.02:
        return {"answer": "I could not find this in the course materials. Try rephrasing, or add the "
                          "relevant notes in the document library.", "sources": [], "mode": "refused",
                "note": "", "confidence": "none"}
    confidence = index.confidence(query, hits[0]["score"])
    note, mode, answer = "", "extractive", None
    if api_key:
        try:
            answer, mode = answer_llm(question, hits, history, api_key, model, student), "gemini"
        except llm.LLMError as err:
            note = f"Gemini was unavailable ({err}) so the answer below is taken directly from the materials."
    if answer is None:
        answer = answer_extractive(index, query, hits)
    return {"answer": answer, "sources": hits, "mode": mode, "note": note, "confidence": confidence}


# ----------------------------------- quiz ----------------------------------
def make_cloze_quiz(index, topic="", n=5, seed=None):
    """Fill-in-the-blank multiple choice questions built from the materials."""
    rng = random.Random(seed)
    if topic.strip():
        pool = [h["chunk"] for h in index.search(topic, k=10) if h["score"] >= MIN_SCORE * 0.7]
    else:
        pool = list(index.chunks)
        rng.shuffle(pool)
    total = len(index.chunks)
    vocab = {w: math.log(total / df) for w, df in index.doc_freq.items() if df >= 1}
    questions, used = [], set()
    for chunk in pool:
        for sentence in _sentences(clean_md(chunk.text)):
            words = sentence.split()
            if not 9 <= len(words) <= 30 or sentence in used:
                continue
            tokens = [re.sub(r"[^a-z]", "", w.lower()) for w in words]
            options = [(vocab.get(t, 0), t) for t in tokens if len(t) >= 6 and t in vocab and t not in STOP]
            if not options:
                continue
            options.sort(reverse=True)
            _, answer = options[0]
            in_sentence = set(tokens)
            target_idf = vocab[answer]
            local = index.source_words.get(chunk.source, set())
            distractors = sorted((w for w in local if w not in in_sentence and len(w) >= 6 and w != answer),
                                 key=lambda w: abs(vocab[w] - target_idf))[:12]
            if len(distractors) < 3:
                distractors = sorted((w for w in vocab if w not in in_sentence and len(w) >= 6),
                                     key=lambda w: abs(vocab[w] - target_idf))[:12]
            if len(distractors) < 3:
                continue
            picks = rng.sample(distractors, 3)
            blank = re.sub(re.escape(answer), "_____", sentence, count=1, flags=re.I)
            choices = picks + [answer]
            rng.shuffle(choices)
            questions.append({"question": blank, "choices": choices, "answer": answer,
                              "source": f"{chunk.source}, {chunk.section}"})
            used.add(sentence)
            break
        if len(questions) == n:
            break
    return questions
