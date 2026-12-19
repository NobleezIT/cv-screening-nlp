"""Automated CV Screening and Candidate Ranking: demonstration prototype.

Run with:  streamlit run app.py
"""
import os, time, hashlib
from datetime import date
import numpy as np
import pandas as pd
import streamlit as st

import pipeline as pl

HERE = os.path.dirname(os.path.abspath(__file__))
LEX_PATH = os.path.join(HERE, 'data', 'skills_lexicon.csv')
JD_PATH = os.path.join(HERE, 'data', 'job_descriptions.csv')
SAMPLE_DIR = os.path.join(HERE, 'sample_cvs')
MIN_WORDS = 30
MAX_DEMO_CVS = 20

ROUTES = {
    'tfidf': 'TF-IDF (highest observed NDCG)',
    'kw_coverage': 'Keyword matching: coverage',
    'kw_jaccard': 'Keyword matching: Jaccard',
    'sbert': 'Sentence embeddings (all-MiniLM-L6-v2)',
}

st.set_page_config(page_title='CV Screening and Ranking Prototype', page_icon=None, layout='wide')

@st.cache_data
def load_jds():
    if not os.path.exists(JD_PATH):
        return pd.DataFrame(columns=['jd_id', 'title', 'category', 'text', 'competencies'])
    return pd.read_csv(JD_PATH, encoding='utf-8-sig')

@st.cache_resource(show_spinner='Loading the sentence encoder (the first run downloads about 90 MB)...')
def get_model():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'), None
    except Exception as e:                     # not installed, or no internet for the first download
        return None, str(e)[:200]

def sample_files():
    if not os.path.isdir(SAMPLE_DIR):
        return []
    out = []
    for f in sorted(os.listdir(SAMPLE_DIR)):
        if f.lower().endswith(('.pdf', '.docx')):
            with open(os.path.join(SAMPLE_DIR, f), 'rb') as fh:
                out.append((f, fh.read()))
    return out

def unique_files(files):
    """Keep same-named uploads distinct without changing the filename extension."""
    used = set()
    result = []
    for name, data in files:
        stem, ext = os.path.splitext(name)
        candidate = name
        suffix = 1
        while candidate.casefold() in used:
            suffix += 1
            candidate = f'{stem} ({suffix}){ext}'
        used.add(candidate.casefold())
        result.append((candidate, data))
    return result


def input_signature(files, jd_text, competencies):
    """Fingerprint the actual inputs so results cannot refer to a different job or batch."""
    return (jd_text.strip(), tuple(sorted({pl.normalise_text(c) for c in competencies if c.strip()})),
            tuple((name, hashlib.sha256(data).hexdigest()) for name, data in files), date.today().isoformat())


def screen(files, jd_text, competencies, want_embeddings, reference_date=None):
    """Run the whole pipeline on (name, bytes) files. Returns a dict with the results."""
    t_all = time.perf_counter()
    reference_date = reference_date or date.today()
    comps = sorted({pl.normalise_text(c) for c in competencies if pl.normalise_text(c)})
    lex = pl.Lexicon(LEX_PATH, extra_skills=comps)
    res = {'skipped': [], 'timing': {}, 'route_errors': {}, 'reference_date': reference_date.isoformat()}

    t0 = time.perf_counter()
    names, pages = [], []
    for name, data in unique_files(files):
        try:
            pg = pl.parse_cv(name, data)
        except Exception as e:
            res['skipped'].append((name, 'could not be read (%s)' % type(e).__name__)); continue
        if sum(len(p.split()) for p in pg) < MIN_WORDS:
            res['skipped'].append((name, 'no usable text (fewer than %d words; scanned files need OCR, which is not applied)' % MIN_WORDS)); continue
        names.append(name); pages.append(pg)
    res['timing']['parsing'] = time.perf_counter() - t0
    if not names:
        res['empty'] = True
        return res

    t0 = time.perf_counter()
    raw = ['\n'.join(p) for p in pages]
    norm = [pl.normalise_text(t) for t in raw]
    fuzzy = pl.build_fuzzy_table(norm, lex)
    recs = [pl.extract_record(r, n, lex, fuzzy, reference_date) for r, n in zip(raw, norm)]
    res['timing']['extraction'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cv_a = pl.pipeline_a(raw, lex)
    jd_a = pl.pipeline_a([jd_text], lex)[0]
    res['timing']['preprocessing'] = time.perf_counter() - t0
    res['lemmatiser'] = pl.load_nlp() is not None

    scores = {}
    if comps:
        cov, jac = pl.keyword_scores([r['skills'] for r in recs], comps)
        scores['kw_coverage'], scores['kw_jaccard'] = cov, jac
    else:
        res['route_errors']['kw_coverage'] = res['route_errors']['kw_jaccard'] = 'No usable competencies were specified or detected.'
    t0 = time.perf_counter()
    if not jd_a.strip():
        res['route_errors']['tfidf'] = 'The job description has no usable terms after preprocessing.'
    else:
        try:
            scores['tfidf'] = pl.tfidf_scores(cv_a, jd_a)
        except ValueError as exc:
            res['route_errors']['tfidf'] = f'TF-IDF could not build a usable vocabulary: {exc}. Try more substantive CV text or another route.'
    res['timing']['tfidf'] = time.perf_counter() - t0
    res['embedding_error'] = None
    if want_embeddings:
        model, err = get_model()
        if model is None:
            res['embedding_error'] = err
        else:
            t0 = time.perf_counter()
            try:
                scores['sbert'] = pl.embedding_scores(model, pages, jd_text)
            except Exception as exc:
                res['embedding_error'] = str(exc)[:200]
            res['timing']['embeddings'] = time.perf_counter() - t0

    res.update(names=names, recs=recs, scores=scores, comps=comps)
    res['timing']['total'] = time.perf_counter() - t_all
    res['n_fuzzy'] = len(fuzzy)
    return res

def results_frame(res, route, top_n):
    sc = res['scores'][route]
    order = pl.rank_order(sc, res['names'])[:top_n]
    K = set(res['comps']); rows = []
    for rank, i in enumerate(order, 1):
        r = res['recs'][i]
        matched = sorted(K & set(r['skills']))
        rows.append({'Rank': rank, 'CV file': res['names'][i], 'Score': round(float(sc[i]), 4),
                     'Competencies matched': '%d of %d' % (len(matched), len(K)),
                     'Highest education': r['education'] or 'not found',
                     'Years of experience (est.)': r['years_experience'],
                     'Skills found': len(r['skills']), '_i': i})
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ page
st.title('Automated CV Screening and Candidate Ranking')
st.caption('Demonstration prototype for the PGD IT project, National Open University of Nigeria. '
           'It ranks CVs against one job description using natural language processing.')
st.warning('**Decision support only.** The ranking helps a recruiter decide which CVs to read first. It must not be used to reject '
           'candidates automatically. The prototype has no bias-mitigation component and has not been checked for fairness, so it '
           'should not be used on real applicants. Uploaded files are processed in memory and are not stored by this app.')

tab_run, tab_how, tab_study = st.tabs(['Screen CVs', 'How it works', 'Study results'])

with st.sidebar:
    st.header('Settings')
    route = st.radio('Scoring route', list(ROUTES), format_func=ROUTES.get, index=0,
                     help='TF-IDF had the highest observed NDCG in the study; differences were not statistically significant. The embedding route is slower and needs a one-time model download.')
    top_n = st.slider('Candidates to show', 5, 100, 20, step=5)
    compare_all = st.checkbox('Also compute the other routes (for comparison)', value=False,
                              help='Includes the embedding route when the encoder is available, so processing takes longer.')
    st.divider()
    st.caption('Scoring routes follow Chapter Three. Keyword matching is the baseline, TF-IDF and sentence embeddings are compared against it.')

with tab_run:
    jds = load_jds()
    st.subheader('1. Job description')
    choices = ['Write or paste my own'] + [f'{r.jd_id}: {r.title}' for r in jds.itertuples()]
    choice = st.selectbox('Start from one of the ten study job descriptions, or use your own', choices)
    if choice == choices[0]:
        default_text, default_comps = '', ''
    else:
        row = jds.iloc[choices.index(choice) - 1]
        default_text, default_comps = row['text'], row['competencies']
    jd_text = st.text_area('Job description text', value=default_text, height=220, key='jd_text_' + choice,
                           placeholder='Paste the job description here (about 150 to 400 words works best).')
    comps_raw = st.text_input('Required competencies, separated by semicolons (used by the keyword routes)', value=default_comps,
                              key='comps_' + choice,
                              help='If you leave this empty, the skills found in the job description text are used.')
    lex_preview = pl.Lexicon(LEX_PATH)
    if comps_raw.strip():
        competencies = [c for c in comps_raw.split(';') if c.strip()]
    else:
        found, _ = pl.extract_skills_exact(pl.normalise_text(jd_text), lex_preview) if jd_text.strip() else (set(), set())
        competencies = sorted(found)
        if jd_text.strip():
            st.caption('Competencies taken from the job description text: ' + (', '.join(competencies) or 'none found'))

    st.subheader('2. CVs')
    uploads = st.file_uploader('Upload CVs (PDF or DOCX, text-based files only)', type=['pdf', 'docx'], accept_multiple_files=True)
    samples = sample_files()
    use_samples = st.checkbox(f'Use the {len(samples)} fictional sample CVs' if samples else 'Use sample CVs (none found)',
                              value=not uploads and bool(samples), disabled=not samples)
    st.caption('Public demonstration: upload fictional or synthetic CVs only. CV filenames are shown. Do not upload real applicants\u2019 CVs. '
               'The free-hosted demo supports up to 20 CVs per run, including samples.')

    files = [(u.name, u.getvalue()) for u in uploads]
    if use_samples:
        files += samples
    sig = input_signature(files, jd_text, competencies)
    previous = st.session_state.get('res')
    if previous is not None and st.session_state.get('input_signature') != sig:
        st.session_state.pop('res', None)
        st.session_state.pop('input_signature', None)
        st.info('Inputs changed. Click Rank candidates to calculate a new ranking.')

    go = st.button('Rank candidates', type='primary', disabled=not jd_text.strip())
    if go:
        # Never retain successful results following an unsuccessful new run.
        st.session_state.pop('res', None)
        st.session_state.pop('input_signature', None)
        if not files:
            st.error('Upload at least one CV or tick the sample CVs.')
        elif len(files) > MAX_DEMO_CVS:
            st.error(f'This hosted demonstration supports a maximum of {MAX_DEMO_CVS} CVs per run, including sample CVs.')
        elif not any(pl.normalise_text(c) for c in competencies) and route.startswith('kw'):
            st.error('The keyword routes need at least one usable competency.')
        else:
            try:
                with st.spinner('Parsing, preprocessing and scoring...'):
                    result = screen(files, jd_text, competencies, want_embeddings=(route == 'sbert') or compare_all)
                st.session_state['res'] = result
                st.session_state['input_signature'] = sig
            except Exception as exc:
                st.error(f'Screening could not finish ({type(exc).__name__}). Check the files and installed dependencies, then try again.')

    res = st.session_state.get('res')
    if res:
        st.divider(); st.subheader('3. Ranked candidates')
        for name, why in res['skipped']:
            st.warning(f'{name}: {why}. Left out of the ranking.')
        if res.get('empty'):
            st.error('No CV could be read.')
        else:
            if res.get('embedding_error'):
                st.warning('The embedding route is unavailable (' + res['embedding_error'] + '). Check the model installation or select TF-IDF.')
            if not res.get('lemmatiser'):
                st.info('The spaCy model en_core_web_sm is not installed, so words were not lemmatised. Run: python -m spacy download en_core_web_sm')
            if len(res['names']) < 20:
                st.info('With fewer than 20 CVs the TF-IDF weights are fitted on a very small pool and are less reliable. '
                        'The study fitted them on 2,481 CVs.')
            show = route if route in res['scores'] else None
            if show is None:
                st.warning(res['route_errors'].get(route, 'The selected route was not computed in this run. Click Rank candidates to compute it.'))
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric('CVs ranked', len(res['names'])); c2.metric('CVs left out', len(res['skipped']))
                c3.metric('Total time', '%.1f s' % res['timing']['total'])
                df = results_frame(res, show, top_n)
                st.caption('Route: ' + ROUTES[show] + ' | Experience reference date: ' + res['reference_date'])
                st.dataframe(df.drop(columns=['_i']), hide_index=True, width='stretch')
                export = results_frame(res, show, len(res['names'])).drop(columns=['_i']).copy()
                export['CV file'] = export['CV file'].map(lambda v: "'" + v if v.lstrip().startswith(('=', '+', '-', '@')) else v)
                st.download_button('Download full ranking as CSV', export.to_csv(index=False).encode('utf-8'),
                                   file_name='cv_ranking.csv', mime='text/csv')

                with st.expander('Why was a candidate ranked here? (competencies matched and missing)'):
                    K = set(res['comps'])
                    for _, r in df.iterrows():
                        rec = res['recs'][int(r['_i'])]
                        matched = sorted(K & set(rec['skills'])); missing = sorted(K - set(rec['skills']))
                        st.markdown(f"**{r['Rank']}. {r['CV file']}**  \nMatched: {', '.join(matched) or 'none'}  \nNot found: {', '.join(missing) or 'none'}")
                if compare_all and len(res['scores']) > 1:
                    with st.expander('Compare the routes (rank of each CV under each route)'):
                        cmp = pd.DataFrame({'CV file': res['names']})
                        for k, sc in res['scores'].items():
                            order = pl.rank_order(sc, res['names'])
                            rk = np.empty(len(order), dtype=int); rk[order] = np.arange(1, len(order) + 1)
                            cmp[ROUTES[k]] = rk
                        st.dataframe(cmp.sort_values(ROUTES[show]), hide_index=True, width='stretch')
                with st.expander('Processing time by stage'):
                    st.dataframe(pd.DataFrame({'Stage': list(res['timing']), 'Seconds': [round(v, 2) for v in res['timing'].values()]}),
                                 hide_index=True)
                    st.caption('In the study, PDF parsing took about 70% of the time and sentence encoding about 24%.')

with tab_how:
    st.subheader('From CV files to a ranked list')
    st.markdown("""
1. **Parsing.** Text is read page by page from each PDF (pdfplumber) or DOCX file (python-docx). No OCR is applied, so scanned CVs are left out.
2. **Preprocessing.** *Pipeline A* (lexical routes) lower-cases the text, removes punctuation, numbers and web addresses, removes stop words, lemmatises, and keeps multi-word skills together. *Pipeline B* (embedding route) only repairs spacing and line breaks, keeps punctuation and stop words, and splits the text into chunks of about 150 words.
3. **Extraction.** Skills are matched against a lexicon of 237 skills with aliases (plus close spelling variants). The highest education level and the years of experience are read from degree names and date ranges. In the demo, ongoing employment is measured up to the current date; the study used January 2021.
4. **Scoring.** *Keyword matching* compares the extracted skills with the job description's competencies (coverage and Jaccard). *TF-IDF* uses cosine similarity between TF-IDF vectors. *Sentence embeddings* use the mean of the chunk vectors from all-MiniLM-L6-v2, without fine-tuning.
5. **Ranking.** CVs are sorted from highest to lowest score. Ties are broken by file name so that the order is always the same.
""")
    st.info('The prototype ranks CVs against one job description at a time. The score expresses fit with that job and is not a general rating of a candidate.')

with tab_study:
    st.subheader('Main results of the study (Chapter Four)')
    st.markdown('Evaluated on 2,481 CVs from the public Resume Dataset and ten job descriptions written for the study. '
                'Category labels cover all ten job descriptions; graded judgements by two annotators cover five.')
    st.markdown('**NDCG (higher is better)**')
    st.dataframe(pd.DataFrame({
        'Metric': ['NDCG@10 (category labels)', 'NDCG@20 (category labels)', 'NDCG@50 (category labels)',
                   'NDCG@10 (graded)', 'NDCG@20 (graded)', 'NDCG@50 (graded)'],
        'Keyword baseline': [0.621, 0.564, 0.514, 0.623, 0.669, 0.658],
        'TF-IDF': [0.677, 0.647, 0.605, 0.666, 0.703, 0.695],
        'Sentence embeddings': [0.551, 0.560, 0.555, 0.551, 0.594, 0.593]}), hide_index=True, width='stretch')
    st.markdown("""
- TF-IDF ranked best on NDCG at every cut-off, but no difference between routes was statistically significant after the Holm correction, so this is a tendency.
- The off-the-shelf sentence-embedding route did not beat the keyword baseline at the top of the list.
- Extraction: parse failures 0.04%; education correct for 72.9% of 48 annotated CVs; years of experience within one year for 52.1%.
- Speed: about 1.7 s per CV on a CPU-only laptop (parsing 70%, encoding 24%); ranking one more job description took under 0.2 s once CVs were encoded.
- Two complete runs gave identical rankings. Annotator agreement was substantial (weighted kappa 0.697).
""")
    st.caption('Limits: English CVs from one website, ten job descriptions drafted with AI assistance, two annotators, one computer, '
               'an encoder used without fine-tuning. Not claimed for the Nigerian labour market.')
