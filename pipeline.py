"""CV screening pipeline used by the web app.

The functions follow the study notebooks (Chapter Three): parsing, Pipeline A and B preprocessing,
rule-based extraction, and the keyword, TF-IDF and sentence-embedding scoring routes.
"""
import io, re, time
from collections import Counter, defaultdict
from math import ceil

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- text normalisation
def normalise_text(t):
    t = t.lower()
    t = re.sub(r'\.(?=\s|$)', ' ', t)
    t = t.replace('.', '')
    t = re.sub(r'[^a-z0-9+#\s]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

# ---------------------------------------------------------------- lexicon
class Lexicon:
    def __init__(self, csv_path, extra_skills=()):
        df = pd.read_csv(csv_path).fillna('')
        self.entries = {}
        for _, r in df.iterrows():
            canon = normalise_text(r['skill'])
            al = {normalise_text(a) for a in str(r['aliases']).split(';') if a.strip()}
            self.entries[canon] = {'aliases': al - {canon}, 'source': r['source']}
        for s in extra_skills:                       # skills typed in by the user for this session only
            c = normalise_text(s)
            if c and c not in self.entries:
                self.entries[c] = {'aliases': set(), 'source': 'session'}
        surf = defaultdict(set)
        for c, e in self.entries.items():
            for s in {c} | e['aliases']:
                surf[s].add(c)
        self.surf = surf
        self.maxn = max(len(s.split()) for s in surf)
        self.lookup = {s: frozenset(cs) for s, cs in surf.items()}
        for s, cs in surf.items():
            if len(s) > 3 and s[-1].isalpha():
                for suf in ('s', 'es'):
                    self.lookup.setdefault(s + suf, frozenset(cs))
        self.mw = {s: s for s in surf if ' ' in s}
        for s in list(self.mw):
            if len(s) > 3:
                self.mw.setdefault(s + 's', s); self.mw.setdefault(s + 'es', s)
        self.single_terms = sorted(s for s in surf if ' ' not in s and len(s) >= 7 and s.isalpha())

    def __contains__(self, c):
        return c in self.entries

# ---------------------------------------------------------------- parsing
def parse_cv(name, data):
    """Return a list with the text of each page. Raises ValueError for unsupported files."""
    ext = name.lower().rsplit('.', 1)[-1]
    if ext == 'pdf':
        import pdfplumber
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return [p.extract_text() or '' for p in pdf.pages]
    if ext == 'docx':
        import docx
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            for row in t.rows:
                parts.append(' '.join(c.text for c in row.cells if c.text.strip()))
        return ['\n'.join(parts)]
    raise ValueError('Unsupported file type: ' + ext)

# ---------------------------------------------------------------- sections, skills, education, years
HEADINGS = {}
for grp, names in {
    'summary': ['summary', 'professional summary', 'career summary', 'summary of qualifications', 'objective', 'career objective', 'profile', 'professional profile', 'executive profile', 'career overview'],
    'skills': ['skills', 'highlights', 'core qualifications', 'qualifications', 'technical skills', 'core competencies', 'areas of expertise', 'skill highlights', 'key skills', 'computer skills'],
    'experience': ['experience', 'work experience', 'professional experience', 'work history', 'employment history', 'professional background', 'relevant experience', 'employment', 'career history'],
    'education': ['education', 'education and training', 'education and certifications', 'academic background', 'academic qualifications', 'training'],
    'other': ['accomplishments', 'certifications', 'additional information', 'interests', 'languages', 'affiliations', 'awards', 'references', 'personal information', 'publications', 'volunteer work', 'activities'],
}.items():
    for n in names:
        HEADINGS[n] = grp

def split_sections(text):
    secs, cur = defaultdict(list), 'header'
    for ln in text.splitlines():
        s = re.sub(r'\s+', ' ', re.sub(r'[^a-z ]', ' ', ln.lower())).strip()
        g = HEADINGS.get(s) if s and len(s.split()) <= 6 else None
        if g:
            cur = g
            continue
        secs[cur].append(ln)
    return {k: '\n'.join(v) for k, v in secs.items()}

def extract_skills_exact(norm_text, lex):
    toks = norm_text.split(); n = len(toks); found = set()
    for i in range(n):
        for k in range(1, lex.maxn + 1):
            if i + k > n:
                break
            c = lex.lookup.get(' '.join(toks[i:i + k]))
            if c:
                found.update(c)
    return found, set(toks)

FUZZY_CUTOFF = 92
FUZZY_BLOCK = {'collection', 'spelling', 'smelling', 'prospectus'}

def build_fuzzy_table(norm_texts, lex):
    """Spelling variants found in this batch of CVs (same rule as Chapter Three, Section 3.7.4)."""
    from rapidfuzz import process, fuzz
    toks = set()
    for nt in norm_texts:
        toks.update(nt.split())
    table = {}
    for tok in toks:
        if len(tok) < 7 or not tok.isalpha() or tok in lex.lookup or tok in FUZZY_BLOCK:
            continue
        m = process.extractOne(tok, lex.single_terms, scorer=fuzz.ratio, score_cutoff=FUZZY_CUTOFF)
        if m and m[0][0] == tok[0] and abs(len(m[0]) - len(tok)) <= 2:
            table[tok] = m[0]
    return table

LEVELS = ['secondary', 'diploma', 'bachelor', 'master', 'doctorate']
_NOT_SW = r'(?!\s*(?i:office|excel|word|access|project|windows|powerpoint|sql|outlook|dynamics|visio))'
_EDU_ANY = {
 'doctorate': [r'(?i)\b(?:ph\.?\s?d|doctorate|doctor of (?:philosophy|education|science))\b'],
 'master': [r"(?i)\bmaster(?:'?s)?\b", r'(?i)\bm\.?\s?sc\b', r'(?i)\bmba\b', r'(?i)\bm\.?\s?eng\b', r'(?i)\bm\.?\s?ed\b'],
 'bachelor': [r"(?i)\bbachelor(?:'?s)?\b", r'(?i)\bb\.?\s?sc\b', r'(?i)\bb\.?\s?eng\b', r'(?i)\bb\.?\s?tech\b', r'(?i)\bb\.?\s?ed\b', r'(?i)\bbba\b', r'(?i)\bbfa\b', r'(?i)\bbsn\b'],
 'diploma': [r'(?i)\bdiploma\b', r"(?i)\bassociate(?:'?s)?\b", r'(?i)\bhnd\b', r'(?i)\bond\b', r'\bA\.?A\.?S\b'],
 'secondary': [r'(?i)\bhigh school\b', r'(?i)\bged\b', r'(?i)\bssce\b', r'(?i)\bwaec\b', r'(?i)\bsecondary school\b'],
}
_EDU_SHORT = {'master': [r'\bM\.?A\.?\b' + _NOT_SW, r'\bM\.?S\.?\b' + _NOT_SW], 'bachelor': [r'\bB\.?A\.?\b', r'\bB\.?S\.?\b']}
EDU_ANY = {k: [re.compile(p) for p in v] for k, v in _EDU_ANY.items()}
EDU_SHORT = {k: [re.compile(p) for p in v] for k, v in _EDU_SHORT.items()}

def extract_education(sections, full_text):
    has_edu = bool(sections.get('education', '').strip())
    scope = sections['education'] if has_edu else full_text
    scope = re.sub(r'(?i)\b(?:high|secondary) school diploma\b', 'high school', scope)
    found = {lvl for lvl, pats in EDU_ANY.items() if any(p.search(scope) for p in pats)}
    if has_edu:
        found |= {lvl for lvl, pats in EDU_SHORT.items() if any(p.search(scope) for p in pats)}
    for lvl in reversed(LEVELS):
        if lvl in found:
            return lvl
    return None

REF_YEAR, REF_MONTH = 2021, 1          # reference date for "present" (Chapter Three, Section 3.7.4)
REF_MONTHS = REF_YEAR * 12 + REF_MONTH
MONTHS = {m: i + 1 for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])}
_D = (r'(?:(?:(?P<mon{n}>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s+)?'
      r'(?:(?P<mn{n}>0?[1-9]|1[0-2])/)?(?P<yr{n}>(?:19|20)\d{{2}}))')
RANGE_RE = re.compile(_D.format(n=1) + r'\s*(?:to|-|\u2013|\u2014|until|through)\s*(?:' + _D.format(n=2) +
                      r'|(?P<now>present|currently|current|now|today|till date|to date|ongoing))', re.I)

def _ym(yr, mon, mn):
    m = MONTHS[mon[:3].lower()] if mon else (int(mn) if mn else 7)
    return int(yr) * 12 + m

def extract_years(sections, reference_date=None):
    # Default retains the original study cutoff; live app supplies today.
    ref_months = (reference_date.year * 12 + reference_date.month
                  if reference_date is not None else REF_MONTHS)
    if sections.get('experience', '').strip():
        scope = sections['experience']
    else:
        scope = '\n'.join(v for k, v in sections.items() if k != 'education')
    iv = []
    for m in RANGE_RE.finditer(scope):
        s = _ym(m['yr1'], m['mon1'], m['mn1'])
        e = ref_months if m['now'] else _ym(m['yr2'], m['mon2'], m['mn2'])
        e = min(e, ref_months)
        if e < s or e - s > 50 * 12 or s // 12 < 1960:
            continue
        iv.append((s, e))
    iv.sort(); merged = []
    for s, e in iv:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return round(sum(e - s for s, e in merged) / 12.0, 1)

def extract_record(raw_text, norm_text, lex, fuzzy, reference_date=None):
    secs = split_sections(raw_text)
    exact, toks = extract_skills_exact(norm_text, lex)
    fz = set()
    for t in toks:
        s = fuzzy.get(t)
        if s:
            fz |= lex.surf[s]
    return {'skills': sorted(exact | fz), 'education': extract_education(secs, raw_text),
            'years_experience': extract_years(secs, reference_date)}

# ---------------------------------------------------------------- Pipeline A (lexical routes)
_nlp = None
def load_nlp():
    """spaCy lemmatiser. Returns None when the model is not installed (a simpler fallback is then used)."""
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
        except Exception:
            _nlp = False
    return _nlp or None

URL_EMAIL_RE = re.compile(r'(https?://\S+|www\.\S+|\S+@\S+)')
KEEP_SHORT = {'c', 'r'}

def _protect(toks, lex):
    out, i, n = [], 0, len(toks)
    while i < n:
        for k in range(min(lex.maxn, n - i), 1, -1):
            base = lex.mw.get(' '.join(toks[i:i + k]))
            if base:
                out.append(base.replace(' ', '_')); i += k
                break
        else:
            out.append(toks[i]); i += 1
    return out

def _clean_a(text, lex):
    text = URL_EMAIL_RE.sub(' ', text.lower())
    toks = _protect(normalise_text(text).split(), lex)
    out = re.sub(r'[^a-z_+#\s]', ' ', ' '.join(toks))
    return re.sub(r'\s+', ' ', out).strip()

def pipeline_a(texts, lex):
    cleaned = [_clean_a(t, lex) for t in texts]
    nlp = load_nlp()
    out = []
    if nlp is not None:
        for doc in nlp.pipe(cleaned, batch_size=32):
            toks = []
            for tok in doc:
                if tok.is_space or tok.is_stop:
                    continue
                if '_' in tok.text:
                    toks.append(tok.text); continue
                lemma = tok.lemma_.lower().strip()
                if len(lemma) > 1 or lemma in KEEP_SHORT:
                    toks.append(lemma)
            out.append(toks)
    else:   # fallback: stop-word removal without lemmatisation
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW
        for c in cleaned:
            out.append([t for t in c.split() if (t not in SW and (len(t) > 1 or t in KEEP_SHORT))])
    return [' '.join(t) for t in out]

# ---------------------------------------------------------------- Pipeline B (embedding route)
def _strip_repeated_lines(pages, frac=0.5):
    if len(pages) < 2:
        return pages
    counts = Counter()
    for pg in pages:
        for ln in {l.strip() for l in pg.splitlines() if l.strip()}:
            counts[ln] += 1
    thr = max(2, ceil(frac * len(pages)))
    rep = {ln for ln, c in counts.items() if c >= thr}
    return ['\n'.join(l for l in pg.splitlines() if l.strip() not in rep) for pg in pages]

def clean_for_b(pages):
    pages = _strip_repeated_lines(pages)
    text = '\n'.join(pages).replace('\u00a0', ' ')
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
    text = re.sub(r'(?<![.:;!?])\n(?=[a-z])', ' ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def chunk_text(text, target_words=150):
    units = [u.strip() for u in re.split(r'(?<=[.!?])\s+|\n+', text) if u.strip()]
    chunks, cur, n = [], [], 0
    for u in units:
        w = len(u.split())
        if cur and n + w > target_words:
            chunks.append(' '.join(cur)); cur, n = [], 0
        cur.append(u); n += w
    if cur:
        chunks.append(' '.join(cur))
    return chunks

def embedding_scores(model, cv_pages, jd_text):
    """Mean of chunk vectors for each CV, cosine similarity with the mean-pooled job description vector."""
    cv_chunks = [chunk_text(clean_for_b(p)) or [''] for p in cv_pages]
    flat = [c for cs in cv_chunks for c in cs]
    E = model.encode(flat, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    vecs, i = [], 0
    for cs in cv_chunks:
        v = E[i:i + len(cs)].mean(axis=0); vecs.append(v / (np.linalg.norm(v) + 1e-12)); i += len(cs)
    jd_e = model.encode(chunk_text(clean_for_b([jd_text])), normalize_embeddings=True, convert_to_numpy=True)
    jv = jd_e.mean(axis=0); jv = jv / (np.linalg.norm(jv) + 1e-12)
    return np.vstack(vecs) @ jv

# ---------------------------------------------------------------- scoring routes
def keyword_scores(cv_skills, competencies):
    K = set(competencies)
    cov, jac = [], []
    for s in cv_skills:
        inter = len(K & set(s))
        cov.append(inter / len(K) if K else 0.0)
        union = len(K | set(s))
        jac.append(inter / union if union else 0.0)
    return np.array(cov), np.array(jac)

def tfidf_scores(cv_texts_a, jd_text_a):
    from sklearn.feature_extraction.text import TfidfVectorizer
    n = len(cv_texts_a)
    # The study fitted TF-IDF on 2,481 CVs with min_df = 2. A small batch cannot support that, so min_df = 1 is used then.
    vec = TfidfVectorizer(token_pattern=r'(?u)[\w+#]+', lowercase=False, ngram_range=(1, 2), min_df=2 if n >= 20 else 1)
    X = vec.fit_transform(cv_texts_a)
    J = vec.transform([jd_text_a])
    return (J @ X.T).toarray()[0]

def rank_order(scores, ids):
    """Highest score first; ties broken by identifier (Chapter Three, Section 3.7.5)."""
    s = np.round(np.asarray(scores, dtype=float), 8)
    id_rank = np.argsort(np.argsort(np.asarray(ids, dtype=str)))
    return np.lexsort((id_rank, -s))
