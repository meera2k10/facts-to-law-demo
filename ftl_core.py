"""EvidenceBound Facts-to-Law: core pipeline shared by the Streamlit app.
Facts only -> grounding and neutrality checks -> retrieve provisions -> LLM links -> citation checks -> human review.
All cases and all provision texts in this demo are synthetic, not UAE law."""
import os, re, json, time, html as H, urllib.request, urllib.error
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
# Each source: [label, kind, text, party role or '' for a record]. Parties: role -> synthetic name.
CASES = {
 'POLICE-001': {'domain': 'police', 'title': 'Police: theft of a bag from a parked car',
   'parties': {'Victim': 'Sara M. (synthetic)', 'Witness': 'Car park attendant (synthetic)', 'Officer': 'Duty officer (synthetic)'},
   'sources': {
     'S1': ['Victim statement', 'stated', 'On 3 November 2026 at about 19:15 I parked my car on level 2 of the City Mall car park. '
            'I returned at 20:40 and the rear left window was broken. My black laptop bag was missing from the back seat. '
            'The bag held a laptop worth about AED 4,500 and my work ID card. The person who did this was obviously a professional thief.', 'Victim'],
     'S2': ['Witness statement', 'stated', 'At about 20:05 I heard glass breaking on level 2. '
            'I saw a man in a grey hoodie walking quickly towards the stairs carrying a black bag. I did not see his face.', 'Witness'],
     'S3': ['CCTV review log', 'documented', 'Camera L2-07 shows a person in a grey hoodie at the victim\'s car at 20:03. '
            'The same person leaves by stairwell B at 20:06 carrying a dark bag. Footage saved to evidence item EV-112.', ''],
     'S4': ['Police report', 'documented', 'Complaint recorded at 21:30 on 3 November 2026 and signed by the victim. '
            'Broken glass photographed at the scene. Witness contact details recorded.', 'Officer']}},
 'COURT-001': {'domain': 'court', 'title': 'Court: labour claim for unpaid wages and end-of-service amount',
   'parties': {'Claimant': 'Former employee (synthetic)', 'Employer': 'Alpha Trading LLC (synthetic)'},
   'sources': {
     'S1': ['Claimant statement', 'stated', 'I worked for Alpha Trading LLC as a sales coordinator from 1 March 2021 to 31 July 2025. '
            'My last salary of AED 8,000 per month was not paid for June 2025 and July 2025. '
            'I resigned by email on 1 July 2025 and served 30 days notice. '
            'The company has not paid my end-of-service amount. The manager was clearly dishonest with me.', 'Claimant'],
     'S2': ['Employer statement', 'stated', 'Alpha Trading LLC confirms the claimant was employed from 1 March 2021. '
            'The company says the July 2025 salary was held because the claimant did not return a company laptop. '
            'The company says the June 2025 salary was paid in cash on 5 July 2025.', 'Employer'],
     'S3': ['Employment contract', 'documented', 'Unlimited-term contract dated 1 March 2021. Basic salary AED 5,000. Total salary AED 8,000. Notice period 30 days.', ''],
     'S4': ['Bank statement extract', 'documented', 'No salary credit from Alpha Trading LLC in June 2025 or July 2025. '
            'Salary credits of AED 8,000 appear every month from March 2021 to May 2025.', '']}},
 'HOSP-001': {'domain': 'hospital', 'title': 'Hospital: inpatient fall on a medical ward',
   'parties': {'Patient': 'Bed 14, aged 81 (synthetic)', 'Nurse': 'Night nurse (synthetic)', 'Doctor': 'On-call doctor (synthetic)', 'Family': 'Daughter (synthetic)'},
   'sources': {
     'S1': ['Nurse incident report', 'stated', 'On 12 October 2026 at 02:40 the patient in bed 14 was found on the floor beside the bed. '
            'The bed rails were down. The call bell was out of reach. '
            'The patient said she was trying to walk to the bathroom. The night staff were careless.', 'Nurse'],
     'S2': ['Admission record', 'documented', 'Patient aged 81, admitted 10 October 2026 with pneumonia. '
            'Morse fall score on admission was 55. No fall reassessment is recorded after admission.', ''],
     'S3': ['Doctor review note', 'documented', 'Reviewed at 03:10 on 12 October 2026. Small bruise on left hip. '
            'X-ray of the left hip ordered. X-ray at 06:00 showed no fracture.', 'Doctor'],
     'S4': ['Family contact record', 'documented', "The patient's daughter was informed by phone at 09:30 on 12 October 2026.", 'Family']}},
}

def src_label(case, sid): return case['sources'][sid][0]
def src_kind(case, sid): return case['sources'][sid][1]
def src_text(case, sid): return case['sources'][sid][2]
def src_party(case, sid): return case['sources'][sid][3] if len(case['sources'][sid]) > 3 else ''

def load_library(path='law_library_demo.csv'):
    lib = pd.read_csv(path)
    lib['official'] = lib['official'].astype(str).str.lower().isin(['true', '1', 'yes'])
    return lib

# ---------------------------------------------------------------- stage 1: facts
FACT_SYSTEM = """You record facts for a reviewer. You do not judge.
Output JSON: {"facts": [{"text": ..., "source_id": ..., "quote": ..., "kind": "stated" or "documented"}],
              "opinions": [{"source_id": ..., "quote": ...}]}
Rules:
1. Go through every sentence of every source. Each factual sentence becomes exactly one fact; do not merge or summarise.
2. "quote" is the whole sentence copied exactly from the source.
3. "text" restates it neutrally and attributes claims to the source ("The victim says ...", "The admission record shows ...").
4. Never add opinions, motives, blame or legal conclusions (no guilty, negligent, liable, careless, dishonest, at fault, breach).
5. A sentence that is an opinion, judgement or guess about a person goes in "opinions", not in "facts".
6. Keep dates, amounts and times exactly as written."""

def template_facts(case):
    facts = []
    for sid in case['sources']:
        label, kind, text = case['sources'][sid][:3]
        for sent in re.split(r'(?<=\.)\s+', text):
            if sent.strip():
                facts.append({'text': f'{label}{":" if kind == "stated" else " shows:"} {sent.strip()}',
                              'source_id': sid, 'quote': sent.strip(), 'kind': kind})
    return facts

def extract_facts(case, key, model):
    src = '\n'.join(f'[{sid}] {v[0]} ({v[1]}): {v[2]}' for sid, v in case['sources'].items())
    out, note = groq_json(key, model, FACT_SYSTEM, 'Sources:\n' + src)
    facts = out.get('facts') if isinstance(out, dict) else None
    opinions = (out.get('opinions') or []) if facts else []
    mode = 'Groq' if facts else f'Template ({note})'
    facts = facts or template_facts(case)
    for i, f in enumerate(facts, 1):
        f['fact_id'] = f'F{i}'
    return facts, opinions, mode

# ---------------------------------------------------------------- stage 2: checks
JUDGEMENT = ['guilty', 'innocent', 'negligent', 'negligence', 'liable', 'liability', 'careless', 'dishonest', 'at fault',
             'fault', 'breach', 'clearly', 'obviously', 'deliberately', 'lied', 'should have', 'must have', 'malpractice', 'violat']
def _n(s): return re.sub(r'\s+', ' ', str(s)).strip().lower()

def check_facts(case, facts):
    kept, removed = [], []
    for f in facts:
        src = case['sources'].get(f.get('source_id'), ['', '', ''])[2]
        f['party'] = src_party(case, f['source_id']) if f.get('source_id') in case['sources'] else ''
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
            'informed': 'family told disclosure', 'daughter': 'family', 'morse': 'fall risk score', 'reassessment': 'reassess risk',
            'missing': 'theft taking property', 'carrying': 'taking property', 'broken': 'breaking damage vehicle', 'glass': 'breaking damage vehicle',
            'window': 'vehicle', 'car ': 'vehicle', 'camera': 'camera footage', 'footage': 'camera footage preserved', 'saw': 'witness',
            'heard': 'witness', 'complaint': 'complaint victim recorded', 'worth': 'property value', 'bag': 'property'}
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
    facts, opinions, fmode = extract_facts(case, key, model)
    kept, removed = check_facts(case, facts)
    for o in opinions:   # opinions the LLM set aside are shown, not hidden
        if o.get('source_id') in case['sources'] and _n(o.get('quote', '')) in _n(src_text(case, o['source_id'])):
            removed.append({'source_id': o['source_id'], 'quote': o['quote'], 'text': o['quote'], 'reason': 'opinion, not a fact (set aside by AI)'})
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

def report_html(cid, case, res, table, reviewer, today, fs=None, summary=None):
    e = lambda x: H.escape(str(x))
    rf = ''.join(f"<tr><td>{f['fact_id']}</td><td>{f['kind']}</td><td>{f['source_id']}</td><td>{e(f['text'])}</td></tr>" for f in res['facts'])
    rr = ''.join(f"<tr><td>{x.get('source_id','')}</td><td>{e(x.get('quote',''))}</td><td>{e(x['reason'])}</td></tr>" for x in res['removed'])
    rl = ''.join(f"<tr><td>{x.fact_id}</td><td>{x.article_id}{' <b>(DEMO)</b>' if x.demo_text else ''}</td><td>{e(x.provision)}</td>"
                 f"<td>{e(x.why)}</td><td>{x.confidence}</td><td>{x.decision}</td></tr>" for x in table.itertuples())
    def _orig(v):
        if len(v) > 4 and v[4]:
            m = v[4]; other = m['original'] if m['lang'] == 'ar' else m['translation']
            return f"<div dir='rtl' style='text-align:right;color:#444;margin:4px 0'>{'Original Arabic' if m['lang']=='ar' else 'Arabic translation'}: {e(other)}</div>"
        return ''
    srcs = ''.join(f'<li><b>{s}</b> {e(v[0])}{" (voice, " + LANGS[v[4]["lang"]] + ")" if len(v) > 4 and v[4] else ""}: {e(v[2])}{_orig(v)}</li>'
                   for s, v in case['sources'].items())
    fs = fs or fact_sheet(case, res, table)
    parties_html = ('<h2>Parties</h2><table><tr><th>Role</th><th>Name</th><th>Sources</th><th>Facts</th></tr>' +
                    ''.join(f"<tr><td>{e(p['role'])}</td><td>{e(p['name'])}</td><td>{', '.join(p['sources'])}</td><td>{', '.join(p['facts'])}</td></tr>"
                            for p in fs['parties']) + '</table>') if fs['parties'] else ''
    timeline_html = ('<h2>Timeline</h2><table><tr><th>When</th><th>Fact</th><th>Source</th></tr>' +
                     ''.join(f"<tr><td>{x['when']}</td><td>{e(x['fact'])}</td><td>{x['source']}</td></tr>" for x in fs['timeline']) + '</table>') if fs['timeline'] else ''
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{cid}</title><style>
body{{font-family:system-ui,Arial;max-width:1000px;margin:24px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;width:100%;margin:8px 0 20px}}td,th{{border:1px solid #ccc;padding:6px;vertical-align:top;font-size:14px}}
th{{background:#f3f3f3;text-align:left}}.note{{background:#fff4d6;padding:10px;border-radius:6px}}</style></head><body>
<h1>{cid}: {e(case['title'])}</h1><p class='note'>Facts-only record and candidate provisions for human review. No finding of fault or liability.
Provisions marked DEMO are synthetic test text, not law. Generated {today} | facts: {res['modes']['facts']} | links: {res['modes']['links']} | reviewer: {e(reviewer)}</p>
{summary_html(summary) if summary else ''}{parties_html}<h2>Sources</h2><ul>{srcs}</ul>{timeline_html}<h2>Recorded facts</h2><table><tr><th>ID</th><th>Kind</th><th>Source</th><th>Fact</th></tr>{rf}</table>
<h2>Removed as opinion or ungrounded</h2><table><tr><th>Source</th><th>Text</th><th>Reason</th></tr>{rr}</table>
<h2>Candidate provisions</h2><table><tr><th>Fact</th><th>Article</th><th>Provision</th><th>Why relevant</th><th>Confidence</th><th>Decision</th></tr>{rl}</table>
</body></html>"""

# ---------------------------------------------------------------- fact sheet: timeline
MONTHS = 'january february march april may june july august september october november december'.split()
DATE_RE = re.compile(r'(\d{1,2}) (' + '|'.join(m.capitalize() for m in MONTHS) + r') (\d{4})')
TIME_RE = re.compile(r'\b(\d{2}):(\d{2})\b')

def timeline(case, facts):
    """Order facts that carry a time or date. A time without a date takes the last date seen in the same source."""
    rows, last_date = [], {}
    all_dates = [d for v in case['sources'].values() for d in DATE_RE.findall(v[2])]
    case_date = (int(all_dates[-1][2]), MONTHS.index(all_dates[-1][1].lower()) + 1, int(all_dates[-1][0])) if all_dates else None
    for f in facts:
        sid = f['source_id']
        q = f.get('quote', '') + ' ' + f.get('text', '')
        d = DATE_RE.search(q)
        if d:
            last_date[sid] = (int(d.group(3)), MONTHS.index(d.group(2).lower()) + 1, int(d.group(1)))
        else:
            ds = DATE_RE.findall(src_text(case, sid))
            if ds and sid not in last_date:
                y, m, dd = ds[0][2], ds[0][1], ds[0][0]
                last_date[sid] = (int(y), MONTHS.index(m.lower()) + 1, int(dd))
        t = TIME_RE.search(q)
        if not d and not t:
            continue
        date_key = last_date.get(sid) or case_date   # undated times: assume the incident day
        if not date_key:
            continue
        hhmm = (int(t.group(1)), int(t.group(2))) if t else (99, 99)
        rows.append({'when': f"{date_key[2]:02d}/{date_key[1]:02d}/{date_key[0]}" + (f" {hhmm[0]:02d}:{hhmm[1]:02d}" if t else ''),
                     'sort': date_key + hhmm, 'fact_id': f['fact_id'], 'fact': f['text'], 'source': sid, 'kind': f['kind']})
    return sorted(rows, key=lambda r: r['sort'])

def fact_sheet(case, res, table):
    """Structured case fact sheet: parties, evidence, facts by party, timeline, provisions, removed opinions."""
    parties = [{'role': r, 'name': n, 'sources': [s for s in case['sources'] if src_party(case, s) == r],
                'facts': [f['fact_id'] for f in res['facts'] if f.get('party') == r]} for r, n in case.get('parties', {}).items()]
    evidence = [{'id': s, 'label': src_label(case, s) + (' (voice, ' + LANGS[case['sources'][s][4]['lang']] + ')' if len(case['sources'][s]) > 4 and case['sources'][s][4] else ''),
                 'kind': src_kind(case, s), 'from': src_party(case, s) or 'record',
                 'facts': [f['fact_id'] for f in res['facts'] if f['source_id'] == s]} for s in case['sources']]
    return {'parties': parties, 'evidence': evidence, 'timeline': timeline(case, res['facts']),
            'stated': [f for f in res['facts'] if f['kind'] == 'stated'],
            'documented': [f for f in res['facts'] if f['kind'] == 'documented'],
            'provisions': table.to_dict('records') if len(table) else [], 'removed': res['removed']}

# ---------------------------------------------------------------- knowledge graph
GRAPH_COLORS = {'case': '#534AB7', 'party': '#D4537E', 'source': '#888780', 'stated': '#378ADD', 'documented': '#1D9E75',
                'provision': '#BA7517', 'accept': '#3B6D11', 'reject': '#A32D2D', 'opinion': '#E24B4A'}

def graph_data(cid, case, res, table):
    N, E = [], []
    def node(i, label, group, size=14, title=''):
        N.append({'id': i, 'label': label, 'color': GRAPH_COLORS[group], 'size': size, 'title': title or label, 'group': group})
    node(cid, cid, 'case', 30, case['title'])
    for r, n in case.get('parties', {}).items():
        node('P:' + r, r, 'party', 18, n); E.append({'from': cid, 'to': 'P:' + r, 'label': 'HAS_PARTY'})
    for s, v in case['sources'].items():
        node('S:' + s, f'{s} {v[0]}', 'source', 14, v[2])
        party = src_party(case, s)
        if party:
            E.append({'from': 'P:' + party, 'to': 'S:' + s, 'label': 'GAVE' if v[1] == 'stated' else 'IN_RECORD'})
        else:
            E.append({'from': cid, 'to': 'S:' + s, 'label': 'HAS_RECORD'})
    for f in res['facts']:
        short = f['text'].split(': ', 1)[-1]
        node('F:' + f['fact_id'], f['fact_id'], f['kind'], 11, short)
        E.append({'from': 'S:' + f['source_id'], 'to': 'F:' + f['fact_id'], 'label': 'SUPPORTS'})
    for i, o in enumerate(res['removed']):
        if o.get('source_id') in case['sources']:
            node(f'O:{i}', 'Opinion', 'opinion', 10, f"{o.get('quote', '')} ({o['reason']})")
            E.append({'from': 'S:' + o['source_id'], 'to': f'O:{i}', 'label': 'REMOVED', 'dashes': True})
    for x in (table.to_dict('records') if len(table) else []):
        if x['decision'] == 'reject':
            continue
        pid = 'L:' + x['article_id']
        if pid not in {n['id'] for n in N}:
            node(pid, x['article_id'], 'provision', 15, x['provision'])
        E.append({'from': 'F:' + x['fact_id'], 'to': pid, 'label': 'ACCEPTED' if x['decision'] == 'accept' else 'CHECK',
                  'dashes': x['decision'] != 'accept', 'color': GRAPH_COLORS['accept'] if x['decision'] == 'accept' else None})
    return N, E

def _safe_json(x):
    # case text and AI output end up inside <script>: escape anything that could close the tag or open HTML
    return json.dumps(x).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')

def graph_html(N, E, height=560):
    legend = ''.join(f"<span style='margin-right:14px'><span style='display:inline-block;width:10px;height:10px;border-radius:50%;"
                     f"background:{c};margin-right:4px'></span>{k}</span>"
                     for k, c in [('Case', GRAPH_COLORS['case']), ('Party', GRAPH_COLORS['party']), ('Source', GRAPH_COLORS['source']),
                                  ('Stated fact', GRAPH_COLORS['stated']), ('Documented fact', GRAPH_COLORS['documented']),
                                  ('Provision', GRAPH_COLORS['provision']), ('Removed opinion', GRAPH_COLORS['opinion'])])
    return f"""<div style='font:13px system-ui,Arial;color:#555;margin-bottom:6px'>{legend}</div>
<div id='g' style='height:{height}px;border:1px solid #ddd;border-radius:10px;background:#fff'></div>
<script src='https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js'></script>
<script>
const nodes = new vis.DataSet({_safe_json(N)});
const edges = new vis.DataSet({_safe_json([{**e, 'arrows': 'to', 'font': {'size': 10, 'color': '#555', 'strokeWidth': 3, 'strokeColor': '#ffffff'},
                                            'color': {'color': e.get('color') or '#bbb'}} for e in E])});
new vis.Network(document.getElementById('g'), {{nodes, edges}}, {{
  nodes: {{shape: 'dot', font: {{size: 14, color: '#111', strokeWidth: 3, strokeColor: '#ffffff'}}, borderWidth: 0}},
  edges: {{smooth: {{type: 'continuous'}}, width: 1}},
  physics: {{solver: 'forceAtlas2Based', forceAtlas2Based: {{gravitationalConstant: -60, springLength: 90}}, stabilization: {{iterations: 200}}}},
  interaction: {{hover: true, tooltipDelay: 100}}
}});
</script>"""

# ---------------------------------------------------------------- voice: Whisper transcription + bilingual translation
GROQ_STT_URL = 'https://api.groq.com/openai/v1/audio/transcriptions'
STT_MODEL = 'whisper-large-v3-turbo'
LANGS = {'ar': 'Arabic', 'en': 'English'}

def groq_transcribe(key, audio_bytes, filename='speech.wav', language='en'):
    """Speech to text in the spoken language. Returns (text or None, note)."""
    if not key:
        return None, 'no key'
    boundary = 'ftl' + os.urandom(8).hex()
    parts = []
    for name, value in (('model', STT_MODEL), ('language', language), ('response_format', 'json'), ('temperature', '0')):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    safe_name = re.sub(r'[^A-Za-z0-9._-]', '_', filename) or 'speech.wav'
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
                 f'Content-Type: application/octet-stream\r\n\r\n'.encode() + audio_bytes + b'\r\n')
    parts.append(f'--{boundary}--\r\n'.encode())
    req = urllib.request.Request(GROQ_STT_URL, data=b''.join(parts), headers={
        'Authorization': 'Bearer ' + key, 'Content-Type': f'multipart/form-data; boundary={boundary}', 'User-Agent': 'facts-to-law-demo'})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read().decode()).get('text', '').strip(), 'ok'
    except urllib.error.HTTPError as e:
        return None, 'rate limited, try again in a minute' if e.code == 429 else f'speech service error {e.code}'
    except Exception as e:
        return None, type(e).__name__

TRANSLATE_SYSTEM = """You are a careful legal and medical translator.
Translate the user's text from {src} to {tgt}. Translate faithfully: do not add, remove, soften or summarise anything,
keep names, dates, times, amounts and numbers exactly, and keep opinions as the speaker said them.
Output JSON: {{"translation": "..."}}"""

def translate(key, model, text, src, tgt):
    out, note = groq_json(key, model, TRANSLATE_SYSTEM.format(src=LANGS[src], tgt=LANGS[tgt]), text)
    t = out.get('translation') if isinstance(out, dict) else None
    return (t.strip(), 'ok') if t else (None, note)

# ---------------------------------------------------------------- story, gaps and next steps (no verdicts)
VERDICT_WORDS = JUDGEMENT + ['committed', 'crime was', 'offence was', 'offense was', 'perpetrator', 'convict', 'proven', 'proves', 'proof that', 'definitely']

SUMMARY_SYSTEM = """You help a {role} prepare a case. You never decide whether a crime, breach or error happened.
You get numbered facts (F-ids) and provisions to check (article ids). Output JSON:
{{"story": [{{"sentence": "...", "facts": ["F1"]}}],
  "gaps": [{{"gap": "...", "facts": ["F2"]}}],
  "next_steps": [{{"step": "...", "owner": "...", "why": "...", "facts": ["F3"], "provisions": ["ID"]}}]}}
Rules:
1. story: 3 to 6 short sentences telling what happened in time order, using only the facts; attribute claims ("the victim says").
2. gaps: what the facts do not yet show that a {role} would want to know (identity, proof, missing record, conflicting accounts).
3. next_steps: 3 to 6 practical actions (collect, verify, interview, preserve, notify, review policy). owner is a role such as
   {owners}. Every step cites at least one fact id; cite provision ids only from the list given.
4. Never say anyone is guilty, liable, negligent or at fault, and never say a crime or breach was committed or proven.
5. Use only the ids given. Plain English."""

ROLES = {'police': ('police investigator', 'investigating officer, prosecutor, victim support'),
         'court': ('court case officer', "claimant's lawyer, employer's lawyer, court case officer"),
         'hospital': ('patient-safety reviewer', 'ward nurse, doctor, patient-safety team, family liaison')}

# Template rules used when the AI is off: (domain, words in any fact, kind, text, owner)
NEXT_RULES = [
 ('police', ['cctv', 'camera', 'footage'], 'step', 'Collect footage from nearby cameras and the stairwell exit to follow the person seen.', 'investigating officer'),
 ('police', ['did not see his face', 'not see his face'], 'gap', 'No one has identified the person; the witness did not see a face.', ''),
 ('police', ['witness'], 'step', 'Take a full signed statement from the witness and ask for a description.', 'investigating officer'),
 ('police', ['worth', 'aed'], 'step', 'Ask the victim for proof of ownership and value (receipt, serial number).', 'investigating officer'),
 ('police', ['worth', 'aed'], 'gap', 'Ownership and value of the stolen items are stated but not yet documented.', ''),
 ('police', ['id card'], 'step', 'Advise the victim to report the lost work ID card to the employer.', 'victim support'),
 ('police', ['glass', 'broken'], 'step', 'Keep the scene photographs and check the car for fingerprints.', 'investigating officer'),
 ('court', ['cash'], 'gap', 'The employer says June salary was paid in cash; no receipt is in the file.', ''),
 ('court', ['cash'], 'step', 'Ask the employer to produce a signed cash receipt or payroll record for June.', "claimant's lawyer"),
 ('court', ['laptop'], 'step', 'Ask both sides for records on whether the laptop was returned.', 'court case officer'),
 ('court', ['laptop'], 'gap', 'No record shows whether the laptop was returned.', ''),
 ('court', ['end-of-service'], 'step', 'Calculate the end-of-service amount from the contract basic salary and dates of service.', "claimant's lawyer"),
 ('court', ['bank'], 'step', 'Obtain the full bank statements for June to August 2025.', "claimant's lawyer"),
 ('hospital', ['no fall reassessment'], 'gap', 'No fall-risk reassessment is recorded after admission.', ''),
 ('hospital', ['no fall reassessment', 'morse'], 'step', 'Check whether a reassessment was done but not recorded, and review the falls care plan.', 'patient-safety team'),
 ('hospital', ['call bell'], 'step', 'Check bedside set-up (call bell, bed height) for high-risk patients on the ward.', 'ward nurse'),
 ('hospital', ['bruise', 'x-ray'], 'step', 'Continue post-fall observations and document follow-up.', 'doctor'),
 ('hospital', ['informed', 'daughter'], 'step', 'Record the open-disclosure conversation and offer a follow-up meeting.', 'family liaison'),
 ('hospital', ['found on the floor'], 'gap', 'No one saw the fall happen; the time of the fall is unknown.', ''),
]

def _check_items(items, key, fact_ids, prov_ids):
    ok = []
    for it in items or []:
        txt = ' '.join(str(it.get(k, '')) for k in (key, 'why'))
        fs = [f for f in it.get('facts', []) if f in fact_ids]
        ps = [p for p in it.get('provisions', []) if p in prov_ids]
        if any(w in txt.lower() for w in VERDICT_WORDS):
            continue
        if it.get('facts') and len(fs) != len(it['facts']):
            continue
        if it.get('provisions') and len(ps) != len(it['provisions']):
            continue
        if key != 'gap' and not fs:
            continue
        ok.append({**it, 'facts': fs, 'provisions': ps})
    return ok

def template_summary(case, res, table):
    tl = timeline(case, res['facts'])
    story = [{'sentence': x['fact'], 'facts': [x['fact_id']]} for x in tl][:6]
    blob = {f['fact_id']: (f.get('quote', '') + ' ' + f['text']).lower() for f in res['facts']}
    gaps, steps, seen = [], [], set()
    provs_by_fact = {}
    for x in (table.to_dict('records') if len(table) else []):
        if x['decision'] != 'reject':
            provs_by_fact.setdefault(x['fact_id'], []).append(x['article_id'])
    for dom, words, kind, text, owner in NEXT_RULES:
        if dom != case['domain'] or text in seen:
            continue
        hits = [fid for fid, b in blob.items() if any(w in b for w in words)]
        if not hits:
            continue
        seen.add(text)
        if kind == 'gap':
            gaps.append({'gap': text, 'facts': hits[:3]})
        else:
            provs = [] if owner in ('victim support', 'family liaison') else sorted({p for h in hits[:2] for p in provs_by_fact.get(h, [])})[:3]
            steps.append({'step': text, 'owner': owner, 'why': 'Based on the recorded facts.', 'facts': hits[:3], 'provisions': provs})
    return {'story': story, 'gaps': gaps, 'next_steps': steps, 'mode': 'Template'}

def summarise(case, res, table, key, model):
    role, owners = ROLES.get(case['domain'], ('reviewer', 'reviewer'))
    rows = table.to_dict('records') if len(table) else []
    provs = [x for x in rows if x['decision'] != 'reject']
    user = ('Facts:\n' + '\n'.join(f"[{f['fact_id']}] {f['text']}" for f in res['facts']) +
            '\n\nTimeline order: ' + ', '.join(x['fact_id'] for x in timeline(case, res['facts'])) +
            '\n\nProvisions to check:\n' + '\n'.join(f"[{x['article_id']}] {x['provision']} (linked to {x['fact_id']}, {x['decision']})" for x in provs))
    out, note = groq_json(key, model, SUMMARY_SYSTEM.format(role=role, owners=owners), user)
    if isinstance(out, dict) and out.get('story'):
        fids = {f['fact_id'] for f in res['facts']}; pids = {x['article_id'] for x in provs}
        s = {'story': _check_items(out.get('story'), 'sentence', fids, pids),
             'gaps': _check_items(out.get('gaps'), 'gap', fids, pids),
             'next_steps': _check_items(out.get('next_steps'), 'step', fids, pids), 'mode': 'AI'}
        dropped = sum(len(out.get(k) or []) for k in ('story', 'gaps', 'next_steps')) - sum(len(s[k]) for k in ('story', 'gaps', 'next_steps'))
        s['dropped'] = dropped
        if s['story'] and s['next_steps']:
            return s
    t = template_summary(case, res, table); t['note'] = note; t['dropped'] = 0
    return t

def summary_html(s):
    e = lambda x: H.escape(str(x))
    cite = lambda it: ' <small>[' + ', '.join(it.get('facts', []) + it.get('provisions', [])) + ']</small>'
    story = ' '.join(e(x['sentence']) + cite(x) for x in s['story'])
    gaps = ''.join(f"<li>{e(x['gap'])}{cite(x)}</li>" for x in s['gaps'])
    steps = ''.join(f"<tr><td>{i}</td><td>{e(x['step'])}</td><td>{e(x.get('owner',''))}</td><td>{e(', '.join(x['facts']))}</td><td>{e(', '.join(x.get('provisions', [])))}</td></tr>"
                    for i, x in enumerate(s['next_steps'], 1))
    return (f"<h2>What happened</h2><p>{story}</p>" + (f"<h2>Gaps in the evidence</h2><ul>{gaps}</ul>" if gaps else '') +
            (f"<h2>Suggested next steps</h2><table><tr><th>#</th><th>Step</th><th>Owner</th><th>Facts</th><th>Provisions</th></tr>{steps}</table>" if steps else '') +
            "<p class='note'>Suggestions only. Whether an offence, breach or error happened is decided by the responsible authority, not by this tool.</p>")

# ---------------------------------------------------------------- evidence for and against a claim (argument map)
# Claims are neutral questions about what happened. Rules: (words in the fact, stance, reason). Stance: for / against / gap.
CLAIMS = {
 'POLICE-001': [
   ('The bag was taken from the victim\'s car on 3 November 2026.', [
     (['bag was missing'], 'for', 'The victim reports the bag missing from the back seat.'),
     (['window was broken'], 'for', 'The victim found a window broken on return.'),
     (['glass breaking'], 'for', 'An independent witness heard glass breaking at the time.'),
     (['carrying a black bag'], 'for', 'The witness saw a man leaving with a black bag.'),
     (["at the victim's car"], 'for', 'Camera shows a person at the victim\'s car during the gap.'),
     (['carrying a dark bag'], 'for', 'Camera shows the person leaving with a bag.'),
     (['broken glass photographed'], 'for', 'Police recorded broken glass at the scene.'),
     (['worth about'], 'gap', 'Ownership and value of the bag are stated, not yet documented.')]),
   ('The person in the grey hoodie on camera is the person who took the bag.', [
     (["at the victim's car"], 'for', 'Camera places the person at the car at 20:03.'),
     (['carrying a dark bag'], 'for', 'The same person leaves at 20:06 with a dark bag.'),
     (['grey hoodie walking'], 'for', 'Witness description matches the camera (grey hoodie, bag).'),
     (['did not see his face'], 'against', 'No one saw the face, so identity is not established.'),
     (['carrying a dark bag'], 'gap', 'Camera says "dark bag"; the victim says "black" — the bag itself has not been recovered.')])],
 'COURT-001': [
   ('The June 2025 salary was paid.', [
     (['paid in cash'], 'for', 'The employer says it was paid in cash on 5 July 2025.'),
     (['was not paid'], 'against', 'The claimant says June and July were not paid.'),
     (['no salary credit'], 'against', 'Bank record shows no salary credit in June or July 2025.'),
     (['appear every month'], 'against', 'Salary was always paid by bank before, so cash would be a change.'),
     (['paid in cash'], 'gap', 'No cash receipt or signed payroll record is in the file.')]),
   ('The claimant did not return the company laptop.', [
     (['return a company laptop'], 'for', 'The employer says the laptop was not returned.'),
     (['return a company laptop'], 'gap', 'No handover record either way; the claimant has not answered this point.')])],
 'HOSP-001': [
   ('Falls care matched the patient\'s risk level.', [
     (['morse fall score'], 'for', 'Fall risk was assessed on admission (score recorded).'),
     (['no fall reassessment'], 'against', 'No reassessment is recorded after admission.'),
     (['call bell was out of reach'], 'against', 'The call bell was out of reach for a high-risk patient.'),
     (['trying to walk to the bathroom'], 'gap', 'Toileting help offered overnight is not recorded.'),
     (['no fall reassessment'], 'gap', 'A reassessment may have been done but not written down.')]),
   ('The patient was reviewed and the family told after the fall.', [
     (['reviewed at 03:10'], 'for', 'A doctor reviewed the patient 30 minutes after she was found.'),
     (['x-ray of the left hip ordered'], 'for', 'Imaging was ordered for the hip.'),
     (['showed no fracture'], 'for', 'The X-ray result is recorded.'),
     (['daughter was informed'], 'for', 'The daughter was told by phone at 09:30.'),
     (['found on the floor'], 'gap', 'The exact time of the fall is unknown; no one saw it.')])],
}

def template_argument(cid, claim_idx, res):
    claim, rules = CLAIMS[cid][claim_idx]
    blob = {f['fact_id']: (f.get('quote', '') + ' ' + f['text']).lower() for f in res['facts']}
    items = {'for': [], 'against': [], 'gap': []}
    for words, stance, reason in rules:
        hits = [fid for fid, b in blob.items() if any(w in b for w in words)]
        if hits:
            items[stance].append({'facts': hits[:2], 'reason': reason})
    return {'claim': claim, **items, 'mode': 'Template'}

ARG_SYSTEM = """You help a reviewer weigh recorded facts for and against ONE neutral claim. You never decide the claim.
Output JSON: {"for": [{"facts": ["F1"], "reason": "..."}], "against": [{"facts": ["F2"], "reason": "..."}],
              "gap": [{"facts": ["F3"], "reason": "..."}], "summary": "..."}
Rules: put a fact under "for" if it makes the claim more likely, "against" if it makes it less likely; "gap" for what is
missing or unclear. Each reason is one short neutral sentence. Note whether a fact is a statement (a person's account) or a
record (document, camera, test). "summary" is 2-3 sentences describing the balance of the recorded evidence and the main gap.
Never say the claim is true, false, proven, or that anyone is guilty, lying, liable or negligent. Use only the fact ids given."""

ARG_BANNED = VERDICT_WORDS + ['is true', 'is false', 'lying', 'lied', 'false claim', 'not credible', 'credible']

def ai_argument(case, claim, res, key, model):
    user = f'Claim: {claim}\n\nFacts:\n' + '\n'.join(f"[{f['fact_id']}] ({f['kind']}) {f['text']}" for f in res['facts'])
    out, note = groq_json(key, model, ARG_SYSTEM, user)
    if not isinstance(out, dict):
        return None, note, 0
    fids = {f['fact_id'] for f in res['facts']}
    result, dropped = {'claim': claim, 'mode': 'AI'}, 0
    for k in ('for', 'against', 'gap'):
        keep = []
        for it in out.get(k) or []:
            fs = [f for f in it.get('facts', []) if f in fids]
            if (it.get('facts') and len(fs) != len(it['facts'])) or (k != 'gap' and not fs) or \
               any(w in str(it.get('reason', '')).lower() for w in ARG_BANNED):
                dropped += 1; continue
            keep.append({'facts': fs, 'reason': str(it.get('reason', ''))})
        result[k] = keep
    summ = str(out.get('summary', ''))
    result['ai_summary'] = '' if any(w in summ.lower() for w in ARG_BANNED) else summ
    dropped += 0 if result['ai_summary'] or not summ else 1
    return result, 'ok', dropped

def argument_summary(arg, res):
    kind = {f['fact_id']: f['kind'] for f in res['facts']}
    def split(items):
        ids = sorted({f for it in items for f in it['facts']}, key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
        return ids, sum(kind.get(i) == 'documented' for i in ids), sum(kind.get(i) == 'stated' for i in ids)
    fi, fd, fs_ = split(arg['for']); ai, ad, as_ = split(arg['against'])
    if fi and not ai:
        lean = 'The recorded facts point one way: they support the claim and none go against it.'
    elif ai and not fi:
        lean = 'The recorded facts point one way: they go against the claim and none support it.'
    elif fd + 0.5 * fs_ > (ad + 0.5 * as_) * 1.5:
        lean = 'More of the recorded evidence supports the claim than goes against it.'
    elif (ad + 0.5 * as_) > (fd + 0.5 * fs_) * 1.5:
        lean = 'More of the recorded evidence goes against the claim than supports it.'
    else:
        lean = 'The recorded evidence is mixed.'
    txt = (f"{lean} For: {len(fi)} fact(s) ({fd} from records, {fs_} from statements). "
           f"Against: {len(ai)} fact(s) ({ad} from records, {as_} from statements). Gaps: {len(arg['gap'])}.")
    if fi and fd == 0:
        txt += ' The support rests only on what people say; no record backs it yet.'
    if arg['gap']:
        txt += ' Main gap: ' + arg['gap'][0]['reason']
    return txt

def argument_graph(arg, res):
    """Fixed layout: claim in the centre, supporting facts on the left, opposing facts on the right, gaps below."""
    text = {f['fact_id']: f['text'] for f in res['facts']}
    N = [{'id': 'C', 'label': _wrap(arg['claim'], 34), 'shape': 'box', 'x': 0, 'y': 0, 'color': '#EEEDFE',
          'font': {'size': 15, 'color': '#26215C'}, 'margin': 12, 'borderWidth': 1}]
    E = []
    kinds = {f['fact_id']: f['kind'] for f in res['facts']}
    def side(items, x, color, label, prefix):
        fill = '#E1F5EE' if prefix == 'F' else '#FCEBEB'
        dark = '#04342C' if prefix == 'F' else '#501313'
        for i, it in enumerate(items):
            nid = f'{prefix}{i}'
            y = (i - (len(items) - 1) / 2) * 105
            ks = {kinds.get(f) for f in it['facts']}
            tag = 'record' if ks == {'documented'} else 'statement' if ks == {'stated'} else 'mixed'
            N.append({'id': nid, 'label': f"{', '.join(it['facts'])} · {tag}\n" + _wrap(it['reason'], 34),
                      'title': ' | '.join(text.get(f, '') for f in it['facts']), 'shape': 'box', 'x': x, 'y': y,
                      'color': {'background': fill, 'border': color}, 'borderWidth': 2 if tag == 'record' else 1,
                      'shapeProperties': {'borderDashes': False if tag == 'record' else [4, 3]},
                      'font': {'size': 13, 'color': dark, 'align': 'left'}, 'margin': 8, 'widthConstraint': {'maximum': 260}})
            E.append({'from': nid, 'to': 'C', 'color': {'color': color}, 'width': 2 if tag == 'record' else 1.2, 'arrows': 'to'})
    side(arg['for'], -420, '#1D9E75', 'supports', 'F')
    side(arg['against'], 420, '#E24B4A', 'against', 'A')
    for i, it in enumerate(arg['gap']):
        nid = f'G{i}'
        x = (i - (len(arg['gap']) - 1) / 2) * 300
        N.append({'id': nid, 'label': _wrap('Gap: ' + it['reason'], 32), 'shape': 'box', 'x': x, 'y': max(200, 60 * max(len(arg['for']), len(arg['against']), 1)), 'color': '#FAEEDA',
                  'font': {'size': 12, 'color': '#633806'}, 'margin': 8})
        E.append({'from': 'C', 'to': nid, 'dashes': True, 'color': {'color': '#BA7517'}, 'arrows': 'to'})
    return N, E

def _wrap(s, n):
    words, lines, cur = str(s).split(), [], ''
    for w in words:
        if len(cur) + len(w) + 1 > n and cur:
            lines.append(cur); cur = w
        else:
            cur = (cur + ' ' + w).strip()
    return '\n'.join(lines + [cur])

def argument_graph_html(N, E, height=620):
    return f"""<div style='font:13px system-ui,Arial;color:#333;margin-bottom:6px;display:flex;justify-content:space-between'>
<span style='color:#0F6E56'>◀ Supports the claim</span><span>Solid border = record · dashed = a person's statement</span><span style='color:#A32D2D'>Goes against the claim ▶</span></div>
<div id='a' style='height:{height}px;border:1px solid #ddd;border-radius:10px;background:#fff'></div>
<script src='https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js'></script>
<script>
const net = new vis.Network(document.getElementById('a'),
  {{nodes: new vis.DataSet({_safe_json(N)}), edges: new vis.DataSet({_safe_json(E)})}},
  {{physics: false, edges: {{smooth: false}}, interaction: {{hover: true, zoomView: true, dragView: true}}}});
net.once('afterDrawing', () => net.fit({{animation: false}}));
</script>"""
