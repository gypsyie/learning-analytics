"""Systematic retrieval test: does the right document come back, and does the
assistant refuse questions the materials cannot answer?"""
import json

import numpy as np
import pandas as pd

from . import config
from .rag import MIN_SCORE, HybridIndex, load_knowledge_base

# (question, expected source file prefix)
IN_DOMAIN = [
    ("How do I solve a quadratic equation?", "05"),
    ("What does the discriminant tell me?", "05"),
    ("How do I find the area of a circle?", "05"),
    ("What is SOH CAH TOA used for?", "05"),
    ("How is percentage change calculated?", "05"),
    ("What is the formula for kinetic energy?", "06"),
    ("State Newton's second law", "06"),
    ("How do I calculate weight from mass?", "06"),
    ("What is Ohm's law?", "06"),
    ("How are frequency and wavelength related to wave speed?", "06"),
    ("What is the difference between ionic and covalent bonds?", "07"),
    ("How do I convert grams to moles?", "07"),
    ("What does a pH below 7 mean?", "07"),
    ("How can I balance a chemical equation?", "07"),
    ("Where does photosynthesis take place?", "08"),
    ("What is the difference between mitosis and meiosis?", "08"),
    ("What ratio do you get when crossing two heterozygous parents?", "08"),
    ("What does the mitochondria do?", "08"),
    ("What is the accounting equation?", "09"),
    ("How do I calculate the break even quantity?", "09"),
    ("What does elasticity of demand measure?", "09"),
    ("What is opportunity cost?", "09"),
    ("How should I structure an essay paragraph?", "10"),
    ("How do I judge whether a historical source is reliable?", "10"),
    ("What should I do when I want to avoid plagiarism in references?", "10"),
    ("How does the Pomodoro technique work?", "02"),
    ("What is spaced repetition and when should I review?", "02"),
    ("How do I take notes with the Cornell method?", "02"),
    ("How many minutes per mark should I spend in an exam?", "03"),
    ("What do command words like evaluate mean?", "03"),
    ("How much sleep do teenagers need?", "04"),
    ("What is the attendance requirement?", "01"),
    ("What is the penalty for handing in work late?", "01"),
    ("When are office hours?", "01"),
    ("Why does a final grade under 60 put a student on the support list?", "01"),
]

OUT_OF_DOMAIN = [
    "Who won the cricket world cup in 2011?",
    "What is the current price of bitcoin?",
    "Give me a recipe for biryani",
    "How do I fix a flat bicycle tyre?",
    "What is the capital of Australia?",
    "Who is the prime minister of Japan?",
    "Explain how neural networks are trained",
    "What are the best tourist spots in Turkey?",
]


def _refused(hit):
    return hit["score"] < MIN_SCORE or hit["keyword"] <= 0.02


def evaluate(index=None):
    index = index or HybridIndex(load_knowledge_base(config.KB_DIR))
    rows, ranks = [], []
    for question, prefix in IN_DOMAIN:
        hits = index.search(question, k=5)
        sources = [h["chunk"].source for h in hits]
        rank = next((i + 1 for i, s in enumerate(sources) if s.startswith(prefix)), None)
        ranks.append(rank)
        rows.append({"question": question, "expected": prefix, "top_source": sources[0],
                     "rank_of_correct": rank, "top_score": round(hits[0]["score"], 3),
                     "confidence": index.confidence(question, hits[0]["score"]),
                     "answered": not _refused(hits[0])})
    ood = []
    for question in OUT_OF_DOMAIN:
        hit = index.search(question, k=1)[0]
        refused = _refused(hit)
        conf = "none" if refused else index.confidence(question, hit["score"])
        ood.append({"question": question, "top_score": round(hit["score"], 3),
                    "refused": refused, "confidence": conf})
    hit1 = np.mean([r == 1 for r in ranks])
    hit3 = np.mean([r is not None and r <= 3 for r in ranks])
    mrr = np.mean([1 / r if r else 0 for r in ranks])
    summary = {
        "documents": len({c.source for c in index.chunks}), "chunks": len(index.chunks),
        "in_domain_queries": len(IN_DOMAIN), "hit_at_1": round(float(hit1), 3),
        "hit_at_3": round(float(hit3), 3), "mrr": round(float(mrr), 3),
        "in_domain_answered": round(float(np.mean([r["answered"] for r in rows])), 3),
        "in_domain_high_confidence": round(float(np.mean([r["confidence"] == "high" for r in rows])), 3),
        "out_of_domain_queries": len(OUT_OF_DOMAIN),
        "out_of_domain_refused": round(float(np.mean([r["refused"] for r in ood])), 3),
        "out_of_domain_flagged_low_confidence": round(float(np.mean([r["confidence"] == "low" for r in ood])), 3),
        "out_of_domain_wrongly_confident": round(float(np.mean([r["confidence"] == "high" for r in ood])), 3),
        "min_score_threshold": MIN_SCORE,
    }
    return summary, pd.DataFrame(rows), pd.DataFrame(ood)


def save(summary, detail, ood):
    config.OUTPUTS_DIR.mkdir(exist_ok=True)
    (config.OUTPUTS_DIR / "rag_eval_summary.json").write_text(json.dumps(summary, indent=2))
    detail.to_csv(config.OUTPUTS_DIR / "rag_eval_queries.csv", index=False)
    ood.to_csv(config.OUTPUTS_DIR / "rag_eval_out_of_domain.csv", index=False)
