"""EvidenceBound Facts-to-Law: core pipeline shared by the Streamlit app.
Facts only -> grounding and neutrality checks -> retrieve provisions -> LLM links -> citation checks -> human review.
All cases and all provision texts in this demo are synthetic, not UAE law."""
import re, json, time, html as H, urllib.request, urllib.error
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

GROQ_URL = 'https://api.groq.com/openai/v1/chat/completions'
DEFAULT_MODEL = 'openai/gpt-oss-120b'
TOP_K, MIN_SIM = 3, 0.05

# ---------------------------------------------------------------- Groq
def groq_json(key, model, system, user, retries=2):
    """Groq chat completion in JSON mode. Returns (dict or None, note)."""
    if not key:
        return None, 'no key'
    body = json.dumps({'model': model, 'temperature': 0, 'response_format': {'type': 'json_object'},
                       'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}).encode()
    for _ in range(retries + 1):
        req = urllib.request.Request(GROQ_URL, data=body, headers={
            'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'User-Agent': 'facts-to-law-demo'})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.loads(r.read().decode())
            return json.loads(out['choices'][0]['message']['content']), 'ok'
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = min(float(e.headers.get('retry-after', 8) or 8), 20)
                time.sleep(wait); continue
            return None, f'Groq HTTP {e.code}'
        except Exception as e:
            return None, f'{type(e).__name__}'
    return None, 'rate limited'

# ---------------------------------------------------------------- demo data
CASES = {
 'COURT-001': {'domain': 'court', 'title': 'Court: labour claim for unpaid wages and end-of-service amount',
   'sources': {
     'S1': ['Claimant statement', 'stated', 'I worked for Alpha Trading LLC as a sales coordinator from 1 March 2021 to 31 July 2025. '
            'My last salary of AED 8,000 per month was not paid for June 2025 and July 2025. '
            'I resigned by email on 1 July 2025 and served 30 days notice. '
            'The company has not paid my end-of-service amount. The manager was clearly dishonest with me.'],
     'S2': ['Employer statement', 'stated', 'Alpha Trading LLC confirms the claimant was employed from 1 March 2021. '
            'The company says the July 2025 salary was held because the claimant did not return a company laptop. '
            'The company says the June 2025 salary was paid in cash on 5 July 2025.'],
     'S3': ['Employment contract', 'documented', 'Unlimited-term contract dated 1 March 2021. Basic salary AED 5,000. Total salary AED 8,000. Notice period 30 days.'],
     'S4': ['Bank statement extract', 'documented', 'No salary credit from Alpha Trading LLC in June 2025 or July 2025. '
            'Salary credits of AED 8,000 appear every month from March 2021 to May 2025.']}},
 'HOSP-001': {'domain': 'hospital', 'title': 'Hospital: inpatient fall on a medical ward',
   'sources': {
     'S1': ['Nurse incident report', 'stated', 'On 12 October 2026 at 02:40 the patient in bed 14 was found on the floor beside the bed. '
            'The bed rails were down. The call bell was out of reach. '
            'The patient said she was trying to walk to the bathroom. The night staff were careless.'],
     'S2': ['Admission record', 'documented', 'Patient aged 81, admitted 10 October 2026 with pneumonia. '
            'Morse fall score on admission was 55. No fall reassessment is recorded after admission.'],
     'S3': ['Doctor review note', 'documented', 'Reviewed at 03:10 on 12 October 2026. Small bruise on left hip. '
            'X-ray of the left hip ordered. X-ray at 06:00 showed no fracture.'],
     'S4': ['Family contact record', 'documented', "The patient's daughter was informed by phone at 09:30 on 12 October 2026."]}},
}

def load_library(path='law_library_demo.csv'):
    lib = pd.read_csv(path)
    lib['official'] = lib['official'].astype(str).str.lower().isin(['true', '1', 'yes'])
    return lib

# ---------------------------------------------------------------- stage 1: facts
FACT_SYSTEM = """You record facts for a reviewer. You do not judge.
Output JSON: {"facts": [{"text": ..., "source_id": ..., "quote": ..., "kind": "stated" or "documented"}]}
Rules: one fact per item; "quote" copied exactly from the source; write "text" neutrally and attribute claims
("The employer says ..."); never add opinions, motives, blame or legal conclusions (no guilty, negligent, liable,
careless, dishonest, at fault, breach); leave out opinions found in the sources; keep dates, amounts and times exactly."""

def template_facts(case):
    facts = []
    for sid, (label, kind, text) in case['sources'].items():
        for sent in re.split(r'(?<=\.)\s+', text):
            if sent.strip():
                facts.append({'text': f'{label}{":" if kind == "stated" else " shows:"} {sent.strip()}',
                              'source_id': sid, 'quote': sent.strip(), 'kind': kind})
    return facts

def extract_facts(case, key, model):
    src = '\n'.join(f'[{sid}] {l} ({k}): {t}' for sid, (l, k, t) in case['sources'].items())
    out, note = groq_json(key, model, FACT_SYSTEM, 'Sources:\n' + src)
    facts = out.get('facts') if isinstance(out, dict) else None
    mode = 'Groq' if facts else f'Template ({note})'
    facts = facts or template_facts(case)
    for i, f in enumerate(facts, 1):
        f['fact_id'] = f'F{i}'
    return facts, mode

# ---------------------------------------------------------------- stage 2: checks
JUDGEMENT = ['guilty', 'innocent', 'negligent', 'negligence', 'liable', 'liability', 'careless', 'dishonest', 'at fault',
             'fault', 'breach', 'clearly', 'obviously', 'deliberately', 'lied', 'should have', 'must have', 'malpractice', 'violat']
def _n(s): return re.sub(r'\s+', ' ', str(s)).strip().lower()

def check_facts(case, facts):
    kept, removed = [], []
    for f in facts:
        src = case['sources'].get(f.get('source_id'), ['', '', ''])[2]
        if not f.get('quote') or _n(f['quote']) not in _n(src):
            removed.append({**f, 'reason': 'quote not found in source'}); continue
        hits = [w for w in JUDGEMENT if w in str(f.get('text', '')).lower()]
        if hits:
            removed.append({**f, 'reason': 'opinion, not a fact: ' + ', '.join(hits)}); continue
        kept.append(f)
    return kept, removed

# ---------------------------------------------------------------- stage 3: retrieve
SYNONYMS = {'salary': 'wage wages', 'paid': 'payment pay', 'credit': 'payment wage', 'held': 'deduct deduction',
            'resigned': 'notice end contract', 'end-of-service': 'gratuity end service', 'laptop': 'employer property tools',
            'employed': 'service years', 'floor': 'fall', 'found': 'fall incident', 'bruise': 'injury', 'x-ray': 'imaging injury',
            'informed': 'family told disclosure', 'daughter': 'family', 'morse': 'fall risk score', 'reassessment': 'reassess risk'}
def _expand(t):
    t = t.lower(); return t + ' ' + ' '.join(v for k, v in SYNONYMS.items() if k in t)

def retrieve(law, domain, facts):
    lib = law[law['domain'] == domain].reset_index(drop=True)
    if not facts or lib.empty:
        return {}, lib
    docs = (lib['heading'] + '. ' + lib['text']).tolist()
    qs = [_expand(f['text'].split(': ', 1)[-1]) for f in facts]
    vec = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), sublinear_tf=True).fit(docs + qs)
    sims = cosine_similarity(vec.transform(qs), vec.transform(docs))
    cands = {}
    for i, f in enumerate(facts):
        order = sims[i].argsort()[::-1][:TOP_K]
        cands[f['fact_id']] = [(lib.loc[j, 'article_id'], round(float(sims[i, j]), 3)) for j in order if sims[i, j] >= MIN_SIM]
    return cands, lib

# ---------------------------------------------------------------- stage 4: links
MAP_SYSTEM = """You help a reviewer find which provisions to read. You do not decide the case.
Output JSON: {"links": [{"fact_id": ..., "article_id": ..., "why": ..., "confidence": "high"|"medium"|"low"}]}
Rules: use only the fact_ids and article_ids given; never cite any other law; "why" is one neutral sentence on what the
provision covers and which fact it relates to; never say anyone broke a rule or is liable, negligent, guilty or at fault;
skip facts with no relevant provision."""

def propose_links(facts, cands, lib, key, model):
    allowed = sorted({a for v in cands.values() for a, _ in v})
    arts = lib[lib['article_id'].isin(allowed)]
    user = ('Facts:\n' + '\n'.join(f"[{f['fact_id']}] {f['text']}" for f in facts) +
            '\n\nCandidate provisions:\n' + '\n'.join(f'[{r.article_id}] {r.heading}: {r.text}' for r in arts.itertuples()) +
            '\n\nRetrieved candidates per fact: ' + json.dumps({k: [a for a, _ in v] for k, v in cands.items()}))
    out, note = groq_json(key, model, MAP_SYSTEM, user) if allowed else (None, 'nothing retrieved')
    links = out.get('links') if isinstance(out, dict) else None
    if links:
        return links, 'Groq'
    heads = lib.set_index('article_id')['heading']
    links = [{'fact_id': f['fact_id'], 'article_id': cands[f['fact_id']][0][0],
              'why': f'Search match (score {cands[f["fact_id"]][0][1]}) with "{heads[cands[f["fact_id"]][0][0]]}".',
              'confidence': 'medium' if cands[f['fact_id']][0][1] >= 0.15 else 'low'}
             for f in facts if cands.get(f['fact_id'])]
    return links, f'Template ({note})'

def check_links(links, facts, cands):
    ids = {f['fact_id'] for f in facts}
    ok, bad = [], []
    for l in links:
        fid, aid, why = l.get('fact_id'), l.get('article_id'), str(l.get('why', ''))
        if fid not in ids:
            bad.append({**l, 'reason': 'unknown fact'}); continue
        if aid not in [a for a, _ in cands.get(fid, [])]:
            bad.append({**l, 'reason': 'article not in retrieved evidence'}); continue
        hits = [w for w in JUDGEMENT if w in why.lower()]
        if hits:
            bad.append({**l, 'reason': 'judgement wording: ' + ', '.join(hits)}); continue
        ok.append(l)
    return ok, bad

# ---------------------------------------------------------------- run + report
def run_case(case, law, key, model):
    facts, fmode = extract_facts(case, key, model)
    kept, removed = check_facts(case, facts)
    cands, lib = retrieve(law, case['domain'], kept)
    links, lmode = propose_links(kept, cands, lib, key, model)
    ok, bad = check_links(links, kept, cands)
    return {'facts': kept, 'removed': removed, 'cands': cands, 'links': ok, 'bad_links': bad,
            'modes': {'facts': fmode, 'links': lmode}}

def link_table(res, law):
    lib = law.set_index('article_id'); facts = {f['fact_id']: f for f in res['facts']}
    return pd.DataFrame([{
        'fact_id': l['fact_id'], 'fact': facts[l['fact_id']]['text'], 'article_id': l['article_id'],
        'provision': f"{lib.loc[l['article_id'], 'law_name']} art. {lib.loc[l['article_id'], 'article_no']}: {lib.loc[l['article_id'], 'heading']}",
        'demo_text': not bool(lib.loc[l['article_id'], 'official']), 'why': l['why'], 'confidence': l.get('confidence', ''),
        'decision': 'pending'} for l in res['links']])

def report_html(cid, case, res, table, reviewer, today):
    e = lambda x: H.escape(str(x))
    rf = ''.join(f"<tr><td>{f['fact_id']}</td><td>{f['kind']}</td><td>{f['source_id']}</td><td>{e(f['text'])}</td></tr>" for f in res['facts'])
    rr = ''.join(f"<tr><td>{x.get('source_id','')}</td><td>{e(x.get('quote',''))}</td><td>{e(x['reason'])}</td></tr>" for x in res['removed'])
    rl = ''.join(f"<tr><td>{x.fact_id}</td><td>{x.article_id}{' <b>(DEMO)</b>' if x.demo_text else ''}</td><td>{e(x.provision)}</td>"
                 f"<td>{e(x.why)}</td><td>{x.confidence}</td><td>{x.decision}</td></tr>" for x in table.itertuples())
    srcs = ''.join(f'<li><b>{s}</b> {e(l)}: {e(t)}</li>' for s, (l, k, t) in case['sources'].items())
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{cid}</title><style>
body{{font-family:system-ui,Arial;max-width:1000px;margin:24px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;width:100%;margin:8px 0 20px}}td,th{{border:1px solid #ccc;padding:6px;vertical-align:top;font-size:14px}}
th{{background:#f3f3f3;text-align:left}}.note{{background:#fff4d6;padding:10px;border-radius:6px}}</style></head><body>
<h1>{cid}: {e(case['title'])}</h1><p class='note'>Facts-only record and candidate provisions for human review. No finding of fault or liability.
Provisions marked DEMO are synthetic test text, not law. Generated {today} | facts: {res['modes']['facts']} | links: {res['modes']['links']} | reviewer: {e(reviewer)}</p>
<h2>Sources</h2><ul>{srcs}</ul><h2>Recorded facts</h2><table><tr><th>ID</th><th>Kind</th><th>Source</th><th>Fact</th></tr>{rf}</table>
<h2>Removed as opinion or ungrounded</h2><table><tr><th>Source</th><th>Text</th><th>Reason</th></tr>{rr}</table>
<h2>Candidate provisions</h2><table><tr><th>Fact</th><th>Article</th><th>Provision</th><th>Why relevant</th><th>Confidence</th><th>Decision</th></tr>{rl}</table>
</body></html>"""
