# CV Screening and Candidate Ranking — demonstration

A PGD Information Technology research prototype developed by Abdulazeez Ahmad. Compares keyword coverage, Jaccard similarity, TF-IDF and sentence embeddings with one job description.

## Try the demo

Select a study job description, use the fictional samples, select a scoring route, and run the ranking. Inspect competency matches and download a CSV.

**Use fictional or synthetic CVs only.** This is not a production recruitment tool, and must not be used for automated hiring or rejection. It has not been evaluated for fairness. The hosted version limits each run to 20 CVs (5 MB per uploaded file).

## Deploy to Streamlit Community Cloud

1. Push the contents of this folder (including .streamlit/config.toml) into a GitHub repository.
2. In https://share.streamlit.io, create an app from the repository.
3. Select branch main, entrypoint app.py, and Python 3.11 in Advanced settings.
4. Deploy; the CPU-only sentence encoder downloads the model on its first use. The lexical routes do not need the encoder; use these if the free host has resource constraints.

## Local run

With Python 3.11:
```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The repository includes only the program, job descriptions, skills lexicon and eight fictional sample CVs, not the research corpus or report. Demo scores should not be interpreted as experimental results.
