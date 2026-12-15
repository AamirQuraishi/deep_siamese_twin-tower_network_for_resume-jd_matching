"""Stateless text similarity. Scores depend on the vacancies in this request."""
from collections import Counter
import math
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

SKILLS = "python java javascript typescript sql c++ c# git docker aws azure react pandas numpy excel tensorflow pytorch keras nlp linux go rust duckdb fastapi html css mysql postgresql mongodb spark redis kubernetes".split()
SKILLS += ["machine learning", "data analysis", "scikit-learn", "next.js", "node.js", "power bi"]


def tokens(text):
    return [w for w in re.findall(r"[\w]+(?:[.-]\w+)*(?:\+\+|#)?", text.casefold())
            if w not in ENGLISH_STOP_WORDS or w == "go"]


def skills(text):
    line = " " + " ".join(tokens(text)) + " "
    return {word for word in SKILLS if f" {word} " in line}


def cosine(resume, jobs):
    if not any(tokens(job) for job in jobs):
        raise ValueError("Include descriptive words in at least one job.")
    vectorizer = TfidfVectorizer(analyzer=tokens, sublinear_tf=True)
    matrix = vectorizer.fit_transform(jobs)
    return (matrix @ vectorizer.transform([resume]).T).toarray().ravel()


def bm25(resume, jobs):
    docs = [Counter(tokens(job)) for job in jobs]
    avg = np.mean([d.total() for d in docs]) or 1
    scores = np.zeros(len(jobs))
    for word in sorted(set(tokens(resume))):
        df = sum(word in d for d in docs)
        idf = math.log(1 + (len(docs) - df + .5) / (df + .5))
        for i, d in enumerate(docs):
            scores[i] += idf * d[word] * 2.5 / (d[word] + 1.5 * (.25 + .75 * d.total() / avg))
    return scores


def compare(resume, jobs):
    if not tokens(resume) or not 1 <= len(jobs) <= 8 or any(not tokens(j) for j in jobs):
        raise ValueError("Enter a résumé and one to eight descriptions with meaningful words.")
    found = skills(resume)
    rows = []
    for job, score in zip(jobs, cosine(resume, jobs)):
        requested = skills(job)
        rows.append(dict(title=job.strip().splitlines()[0][:80], score=round(float(score), 5),
                         matched=sorted(requested & found), absent=sorted(requested - found)))
    return sorted(rows, key=lambda row: -row["score"])
