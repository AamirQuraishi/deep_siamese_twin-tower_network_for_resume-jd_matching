# Role Notes · comparing résumés with job descriptions

[**Live Demo**](https://aamirquraishi.github.io/role-notes/) · Browser-only TF-IDF text comparison. Use the local app for PDF import. The browser version uses Unicode lowercase, which may differ from Python case folding.

A locally run career exploration tool and two separate experiments. Built from Aamir Quraishi’s E&ICT Academy course notebook with AI coding assistance. Use the tool to find vocabulary to investigate. Similar words cannot establish suitability, experience or employability.

![Fictional example ranked in a local browser](demo.png)

## Run locally

Use Python 3.12 in this directory. No keys or cloud services.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python app.py
```

The interactive app uses TF-IDF and skill terms. The synthetic Siamese BiLSTM experiment runs separately. Use the exact loopback address below so the browser passes origin checks. Both `/` and `/index.html` accept query strings. The `/rank` and `/pdf` endpoints accept POST requests from the app.

Open http://127.0.0.1:8741/ and choose **Try fictional examples**. Edit the texts, compare and clear. The sample puts Data analyst first. Only use trusted, redacted files. Text PDFs up to 2 MB and eight pages, no OCR. Local memory only in application code, no document database or analytics. Browser and OS facilities may retain data. Keep this single-user server on loopback.

```text
text / PDF → app.py → ranking.py → job-only TF-IDF vocabulary → cosine order
                                ↳ dictionary intersection and difference
paired CSV → train.py → connected groups → train vocabulary → BiLSTM → class scores
```

The UI uses interpretable lexical cosine, which changes with the comparison set. Word overlap misses synonyms and negation. A small skill dictionary is independent of scoring. BM25 is an offline alternative with unbounded scores.

## Human ranking evaluation

[Vanetik & Kogan (2023), Information 14, 468](https://doi.org/10.3390/info14080468) describe two CS annotators using HR guidance to order five data.world vacancies for each of 30 English CVs. The [authors’ repository](https://github.com/NataliaVanetik/vacancy-resume-matching-dataset) describes anonymized documents and carries GPL-3.0. Original upstream rights and anonymization cannot be independently guaranteed. Keep data separate for research, do not redistribute or identify anyone. Our MIT license excludes these materials. [Netsol](https://huggingface.co/datasets/netsol/resume-score-details) uses GPT-generated data and [JobHop](https://huggingface.co/datasets/Ysskn/JobHop) describes career trajectories. Neither supplies the required independent three-class judgments.

```sh
git clone https://github.com/NataliaVanetik/vacancy-resume-matching-dataset.git ../ranking-data
git -C ../ranking-data checkout --detach 7ee8f043c6e31ee94cb67f5e60b069901b533adf
python benchmark.py ../ranking-data
```

Read each array as ordered one-based job positions per the annotation file. Invalid permutations in records 9 and 28 are excluded for all methods. Average 4-to-0 positional gains across annotators, use tie-aware NDCG@3 and fraction selecting any best mean-gain job (split prediction ties uniformly). Score each of 28 distinct texts against every vacancy, with no supervised training, selection split or fitted CV vocabulary. IDF uses only the fixed jobs. [Run output](benchmark.json) includes median wall time per five jobs on Apple Silicon, excluding ingestion.

| Method | NDCG@3 | Best at 1 |
|---|---:|---:|
| All ties | .7157 | .3143 |
| TF-IDF | .7443 | .4286 |
| BM25 | .8451 | .4286 |

The top prediction included a lowest-gain job for 6 TF-IDF queries and 1 BM25 query. BM25’s deeper ranking improved here, while first-choice agreement stayed equal. Annotators agreed on their first choice just 5 times. Five shared jobs, potential document variants and a tiny convenience sample limit generalization. These are exploratory results on a single collection.

## Three-class research track

The original Day19 notebook repeats one pair with random targets. Its one-epoch replay gave 0.3267 accuracy, which has no predictive interpretation. Relative orders over the same jobs cannot supply disjoint three-class data. No credible real three-class validation is claimed.

```sh
python -m pip install -r requirements-train.txt
python -m pytest -q
python train.py artifacts/check --smoke
python train.py artifacts/check --predict README.md README.md
# Only with authorized, de-identified, human-labeled pairs
python train.py artifacts/study --csv data/pairs.csv
python train.py artifacts/study --predict data/resume.txt data/job.txt
```

Use a fresh output directory. CSV requires applicant_id, job_id, resume_text, jd_text, match_label (0 weak, 1 medium, 2 strong). Require stable IDs across revisions. Review near-duplicates manually. The script unites shared IDs and normalized 140-token inputs transitively, deduplicates pairs, rejects conflicting labels and encoded overlap, then chooses approximately 70/15/15 by size and label balance only. It fails closed for inseparable groups. Vocabulary and weights use training rows only.

Shared 128-dimensional embeddings and bidirectional LSTM (64 each way) feed explicitly masked max pooling. Concatenate ordered vectors, absolute difference and product, then dense 128/64, dropout and softmax. Validation loss controls stopping. Model, vocabulary/config and per-class scores, macro F1, confusion matrix and timing stay local. The one-epoch synthetic 42/9/9 smoke test verifies save/reload equality. Keras may warn about automatic mask propagation, so the code passes the padding mask explicitly. No calibrated probabilities. Future work needs diverse adjudicated labels and an untouched job-disjoint test before considering neural ranking.
