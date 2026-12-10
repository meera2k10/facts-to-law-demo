"""EvidenceBound Facts-to-Law engine (court and hospital).
Pipeline: workbook case -> facts with exact quotes -> opinion/grounding checks -> allowed-fact rules (exclusions)
-> reviewer fact-check -> law links -> claims for/against, gaps with records needed -> confidence scores
-> entity-centred knowledge graph -> final summary. The tool never decides a case: the human decision is final."""
import os, re, json, time, hashlib, html as H, urllib.request, urllib.error
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

GROQ_URL = 'https://api.groq.com/openai/v1/chat/completions'
GROQ_STT_URL = 'https://api.groq.com/openai/v1/audio/transcriptions'
DEFAULT_MODEL = 'openai/gpt-oss-120b'
STT_MODEL = 'whisper-large-v3-turbo'
LANGS = {'ar': 'Arabic', 'en': 'English'}
STATUSES = ['pending', 'verified', 'disputed', 'rejected']
HUMAN_FINAL = 'Human decision is final. This tool records facts and suggests links; it does not decide fault, guilt or liability.'

# ================================================================ Groq
def groq_json(key, model, system, user, retries=2):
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
                time.sleep(min(float(e.headers.get('retry-after', 8) or 8), 20)); continue
            return None, f'AI service error {e.code}'
        except Exception as e:
            return None, type(e).__name__
    return None, 'rate limited'

def groq_transcribe(key, audio_bytes, filename='speech.wav', language='en'):
    if not key:
        return None, 'no key'
    boundary = 'ftl' + os.urandom(8).hex()
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{n}"\r\n\r\n{v}\r\n'.encode()
             for n, v in (('model', STT_MODEL), ('language', language), ('response_format', 'json'), ('temperature', '0'))]
    safe = re.sub(r'[^A-Za-z0-9._-]', '_', filename) or 'speech.wav'
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{safe}"\r\n'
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

TRANSLATE_SYSTEM = """You are a careful legal and medical translator. Translate the user's text from {src} to {tgt}.
Translate faithfully: do not add, remove, soften or summarise anything; keep names, dates, times, amounts and numbers exactly;
keep opinions as the speaker said them. Output JSON: {{"translation": "..."}}"""

def translate(key, model, text, src, tgt):
    out, note = groq_json(key, model, TRANSLATE_SYSTEM.format(src=LANGS[src], tgt=LANGS[tgt]), text)
    t = out.get('translation') if isinstance(out, dict) else None
    return (t.strip(), 'ok') if t else (None, note)

# ================================================================ workbook
def _kw(s):
    return [k.strip().lower() for k in str(s or '').split(';') if k.strip()]

def load_workbook_data(path):
    x = pd.read_excel(path, sheet_name=None, dtype=str)
    x = {k: v.fillna('') for k, v in x.items()}
    cases = {}
    for r in x['Cases'].to_dict('records'):
        if not r['case_id']:
            continue
        cases[r['case_id']] = {
            'case_id': r['case_id'], 'domain': r['domain'].strip().lower(), 'type': r['case_type'], 'title': r['title'],
            'headline': r['headline'], 'central': {'type': r['central_type'], 'name': r['central_name']},
            'priority': r['priority'] or 'Medium', 'due_in_days': int(float(r['due_in_days'] or 0)),
            'received_days_ago': int(float(r['received_days_ago'] or 0)), 'status': r['status'] or 'Open',
            'laws': [l.strip() for l in r['law_ids'].split(',') if l.strip()], 'parties': {}, 'relations': {}, 'sources': {},
            'reliability': {}, 'stake': r.get('stake', ''), 'deadline': r.get('deadline', ''),
            'eosb': (r.get('eosb_basic', ''), r.get('eosb_start', ''), r.get('eosb_end', ''))}
    for r in x['Parties'].to_dict('records'):
        if r['case_id'] in cases:
            cases[r['case_id']]['parties'][r['role']] = r['name']
            cases[r['case_id']]['relations'][r['role']] = r['relation']
    for r in x['Sources'].to_dict('records'):
        if r['case_id'] in cases:
            cases[r['case_id']]['sources'][r['source_id']] = [r['label'], r['kind'] or 'documented', r['text'], r['party_role']]
            cases[r['case_id']]['reliability'][r['source_id']] = (r.get('reliability') or
                                                                  ('official record' if r['kind'] == 'documented' else 'interested party'))
    laws = x['Laws'].copy()
    links = [(r['case_id'], _kw(r['keywords']), r['law_id'], r['why']) for r in x['LawLinks'].to_dict('records')]
    claims = {}
    for r in x['Claims'].to_dict('records'):
        claims.setdefault(r['case_id'], {})[int(float(r['claim_no']))] = {'claim': r['claim'], 'rules': []}
    for r in x['ClaimRules'].to_dict('records'):
        c = claims.get(r['case_id'], {}).get(int(float(r['claim_no'] or 0)))
        if c is not None:
            c['rules'].append((_kw(r['keywords']), r['stance'].strip().lower(), r['reason'], r['record_needed']))
    steps = [(r['case_id'], _kw(r['keywords']), r['step'], r['owner'], r['record_needed']) for r in x['NextSteps'].to_dict('records')]
    excl = [(r['case_id'], _kw(r['keywords']), r['reason'], r['law_id']) for r in x['Exclusions'].to_dict('records')]
    conf = [(r['case_id'], r['point'], _kw(r['side_a_keywords']), _kw(r['side_b_keywords']))
            for r in x.get('Conflicts', pd.DataFrame(columns=['case_id', 'point', 'side_a_keywords', 'side_b_keywords'])).to_dict('records')]
    opts = [(r['case_id'], int(float(r['option_no'] or 0)), r['option'], _kw(r['for_keywords']), _kw(r['against_keywords']), r['consequence'])
            for r in x.get('Options', pd.DataFrame(columns=['case_id', 'option_no', 'option', 'for_keywords', 'against_keywords',
                                                            'consequence'])).to_dict('records')]
    return {'cases': cases, 'laws': laws, 'links': links, 'claims': claims, 'steps': steps, 'exclusions': excl,
            'conflicts': conf, 'options': opts}

def src_party(case, sid):
    v = case['sources'].get(sid, [])
    return v[3] if len(v) > 3 else ''

def law_row(data, law_id):
    m = data['laws'][data['laws']['law_id'] == law_id]
    return m.iloc[0].to_dict() if len(m) else {'law_id': law_id, 'law_name': law_id, 'article_no': '', 'heading': '', 'summary': '',
                                                'source_url': '', 'text_type': ''}

def law_label(data, law_id):
    r = law_row(data, law_id)
    art = f" Art. {r['article_no']}" if r['article_no'] and not str(r['article_no']).lower().startswith('pen') else (f" — {r['article_no']}" if r['article_no'] else '')
    return f"{r['law_name']}{art}: {r['heading']}"

def case_law_ids(data, cid):
    case = data['cases'][cid]
    ids = list(case['laws'])
    for c, _, lid, _ in data['links']:
        if c == cid and lid not in ids:
            ids.append(lid)
    return ids

# ================================================================ facts
JUDGEMENT = ['guilty', 'innocent', 'negligent', 'negligence', 'liable', 'liability', 'careless', 'dishonest', 'at fault', 'fault',
             'breach', 'clearly', 'obviously', 'deliberately', 'lied', 'should have', 'must have', 'must be part', 'malpractice',
             'violat', 'cheat', 'useless', 'never meant', 'gang', 'incompetent']
VERDICT_WORDS = JUDGEMENT + ['committed', 'crime was', 'offence was', 'perpetrator', 'convict', 'proven', 'proves', 'definitely',
                             'is true', 'is false', 'lying', 'not credible']

def _n(s):
    return re.sub(r'\s+', ' ', str(s)).strip().lower()

_RX = {}
def has_words(text, words):
    """Whole-word (prefix) match, so 'relied' does not match 'lied' and 'default' does not match 'fault'."""
    key = id(words)
    if key not in _RX:
        _RX[key] = re.compile(r'\b(' + '|'.join(re.escape(w) for w in words) + r')', re.I)
    return bool(_RX[key].search(str(text)))

def _split(text):
    out = []
    for s in re.split(r'(?<=[.?!])\s+(?=[A-Z0-9])', text.strip()):
        if s.strip():
            out.append(s.strip())
    return out

FACT_SYSTEM = """You record facts for a reviewer. You do not judge.
Output JSON: {"facts": [{"text": ..., "source_id": ..., "quote": ..., "kind": "stated" or "documented"}],
              "opinions": [{"source_id": ..., "quote": ...}]}
Rules: go through every sentence; each factual sentence becomes exactly one fact (do not merge or summarise); "quote" is the whole
sentence copied exactly; "text" restates it neutrally and attributes claims ("The customer says ...", "The admission record shows ...");
never add opinions, blame or legal conclusions; sentences that are opinions or guesses about a person go in "opinions";
keep dates, amounts and times exactly."""

def template_facts(case):
    facts = []
    for sid, v in case['sources'].items():
        label, kind, text = v[0], v[1], v[2]
        for sent in _split(text):
            facts.append({'text': f"{label}{':' if kind == 'stated' else ' shows:'} {sent}", 'source_id': sid, 'quote': sent, 'kind': kind})
    return facts

def extract_facts(case, key, model):
    src = '\n'.join(f'[{sid}] {v[0]} ({v[1]}): {v[2]}' for sid, v in case['sources'].items())
    out, note = groq_json(key, model, FACT_SYSTEM, 'Sources:\n' + src)
    facts = out.get('facts') if isinstance(out, dict) else None
    opinions = (out.get('opinions') or []) if facts else []
    mode = 'AI' if facts else 'Template' + ('' if note == 'no key' else f' ({note})')
    return (facts or template_facts(case)), opinions, mode

def fact_key(f):
    return hashlib.md5((f['source_id'] + '|' + _n(f['quote'])).encode()).hexdigest()[:10]

def check_facts(case, data, cid, facts, opinions):
    """Split facts into kept (with allowed flag) and removed (opinion / not in source)."""
    kept, removed = [], []
    excl = [(kw, reason, lid) for c, kw, reason, lid in data['exclusions'] if c in ('*', cid)]
    for f in facts:
        sid = f.get('source_id')
        src = case['sources'].get(sid, ['', '', ''])[2]
        if not f.get('quote') or _n(f['quote']) not in _n(src):
            removed.append({**f, 'reason': 'quote not found in source'}); continue
        if has_words(f.get('text', ''), JUDGEMENT):
            removed.append({**f, 'reason': 'opinion, not a fact'}); continue
        f = {**f, 'party': src_party(case, sid), 'kind': f.get('kind') if f.get('kind') in ('stated', 'documented') else case['sources'][sid][1]}
        f['reliability'] = case.get('reliability', {}).get(sid) or ('official record' if f['kind'] == 'documented' else 'interested party')
        f['allowed'], f['excluded_reason'], f['excluded_law'] = True, '', ''
        for kw, reason, lid in excl:
            if any(k in _n(f['quote']) for k in kw):
                f['allowed'], f['excluded_reason'], f['excluded_law'] = False, reason, lid
                break
        kept.append(f)
    for o in opinions:
        if o.get('source_id') in case['sources'] and _n(o.get('quote', '')) in _n(case['sources'][o['source_id']][2]):
            removed.append({'source_id': o['source_id'], 'quote': o['quote'], 'text': o['quote'], 'reason': 'opinion, not a fact (set aside by AI)'})
    for i, f in enumerate(kept, 1):
        f['fact_id'] = f'F{i}'
        f['key'] = fact_key(f)
    return kept, removed

# ================================================================ law links
MAP_SYSTEM = """You help a reviewer find which provisions to read. You do not decide the case.
Output JSON: {"links": [{"fact_id": ..., "law_id": ..., "why": ..., "confidence": "high"|"medium"|"low"}]}
Use only the fact ids and law ids given. "why" is one neutral sentence. Never say anyone broke a rule or is liable, negligent,
guilty or at fault. Skip facts with no relevant provision."""
CONF_NUM = {'high': 0.9, 'medium': 0.65, 'low': 0.4}

def template_links(data, cid, facts):
    out = []
    for f in facts:
        if not f['allowed']:
            continue
        q = _n(f['quote'])
        for c, kws, lid, why in data['links']:
            if c == cid and any(k in q for k in kws) and not any(l['fact_key'] == f['key'] and l['law_id'] == lid for l in out):
                out.append({'fact_id': f['fact_id'], 'fact_key': f['key'], 'law_id': lid, 'why': why, 'match': 0.85, 'by': 'rule'})
    # facts with no rule (e.g. new proofs): TF-IDF against the case's laws
    linked = {l['fact_key'] for l in out}
    rest = [f for f in facts if f['allowed'] and f['key'] not in linked]
    ids = case_law_ids(data, cid)
    lib = data['laws'][data['laws']['law_id'].isin(ids)].reset_index(drop=True)
    if rest and len(lib):
        docs = (lib['heading'] + '. ' + lib['summary']).tolist()
        qs = [f['quote'] for f in rest]
        vec = TfidfVectorizer(stop_words='english', sublinear_tf=True).fit(docs + qs)
        sims = cosine_similarity(vec.transform(qs), vec.transform(docs))
        for i, f in enumerate(rest):
            j = int(sims[i].argmax())
            if sims[i, j] >= 0.12:
                out.append({'fact_id': f['fact_id'], 'fact_key': f['key'], 'law_id': lib.loc[j, 'law_id'],
                            'why': f"Word match with \"{lib.loc[j, 'heading']}\".", 'match': round(min(0.7, 0.3 + float(sims[i, j])), 2), 'by': 'search'})
    return out

def ai_links(data, cid, facts, key, model):
    ids = case_law_ids(data, cid)
    allowed = [f for f in facts if f['allowed']]
    user = ('Facts:\n' + '\n'.join(f"[{f['fact_id']}] {f['text']}" for f in allowed) + '\n\nProvisions:\n' +
            '\n'.join(f"[{i}] {law_label(data, i)} — {law_row(data, i)['summary']}" for i in ids))
    out, note = groq_json(key, model, MAP_SYSTEM, user)
    if not isinstance(out, dict) or not out.get('links'):
        return None, note, 0
    by_id = {f['fact_id']: f for f in allowed}
    keep, dropped = [], 0
    for l in out['links']:
        f, lid, why = by_id.get(l.get('fact_id')), l.get('law_id'), str(l.get('why', ''))
        if not f or lid not in ids or has_words(why, VERDICT_WORDS):
            dropped += 1; continue
        keep.append({'fact_id': f['fact_id'], 'fact_key': f['key'], 'law_id': lid, 'why': why,
                     'match': CONF_NUM.get(str(l.get('confidence', 'medium')).lower(), 0.65), 'by': 'AI'})
    return keep, 'ok', dropped

def run_case(case, data, cid, key, model):
    facts, opinions, fmode = extract_facts(case, key, model)
    kept, removed = check_facts(case, data, cid, facts, opinions)
    links, lmode, dropped = None, 'Template', 0
    if key:
        links, note, dropped = ai_links(data, cid, kept, key, model)
        lmode = 'AI' if links is not None else f'Template ({note})'
    if links is None:
        links = template_links(data, cid, kept)
    return {'facts': kept, 'removed': removed, 'links': links, 'dropped': dropped, 'modes': {'facts': fmode, 'links': lmode}}

# ================================================================ reviewer state applied
def apply_review(res, fact_rev, link_rev):
    """fact_rev: key -> {status, text, note}; link_rev: (fact_key, law_id) -> decision. Returns reviewed copies."""
    facts = []
    for f in res['facts']:
        r = fact_rev.get(f['key'], {})
        g = {**f, 'status': r.get('status', 'pending'), 'note': r.get('note', ''), 'edited': False}
        if r.get('text') and r['text'].strip() != f['text'].strip():
            if not has_words(r['text'], JUDGEMENT):
                g['text'], g['edited'] = r['text'].strip(), True
        g['usable'] = g['allowed'] and g['status'] != 'rejected'
        facts.append(g)
    usable = {f['key'] for f in facts if f['usable']}
    links = [{**l, 'decision': link_rev.get((l['fact_key'], l['law_id']), 'pending')} for l in res['links'] if l['fact_key'] in usable]
    return facts, links

# ================================================================ claims, comparison, gaps
REL_W = {'official record': 1.0, 'independent': 1.0, 'party record': 0.75, 'interested party': 0.5}

def weigh_fact(f):
    w = REL_W.get(f.get('reliability'), 1.0 if f['kind'] == 'documented' else 0.5)
    return w * {'verified': 1.2, 'pending': 1.0, 'disputed': 0.5}.get(f['status'], 0)

def claim_view(data, cid, claim_no, facts, gap_rev):
    c = data['claims'].get(cid, {}).get(claim_no)
    if not c:
        return None
    usable = [f for f in facts if f['usable']]
    items = {'for': [], 'against': [], 'gap': []}
    for kws, stance, reason, rec in c['rules']:
        hits = [f for f in usable if any(k in _n(f['quote']) for k in kws)]
        if not hits:
            continue
        it = {'facts': [f['fact_id'] for f in hits[:2]], 'reason': reason, 'record': rec,
              'kinds': sorted({f['kind'] for f in hits[:2]}), 'parties': sorted({f['party'] or 'record' for f in hits[:2]})}
        if stance == 'gap':
            gk = f'{cid}|{claim_no}|{reason}'
            it['gap_key'], it['received'] = gk, bool(gap_rev.get(gk))
        items.get(stance, items['gap']).append(it)
    w = {f['fact_id']: weigh_fact(f) for f in usable}
    fw = sum(max(w.get(i, 0) for i in it['facts']) for it in items['for'])
    aw = sum(max(w.get(i, 0) for i in it['facts']) for it in items['against'])
    open_gaps = sum(1 for g in items['gap'] if not g['received'])
    lean = (fw / (fw + aw)) if fw + aw else 0.5
    certainty = (fw + aw) / (fw + aw + 1.0 * open_gaps) if fw + aw else 0.0
    rec_for = any('documented' in it['kinds'] for it in items['for'])
    rec_ag = any('documented' in it['kinds'] for it in items['against'])
    if items['for'] and items['against']:
        status = 'Disputed — records on both sides' if rec_for and rec_ag else 'Disputed'
    elif items['for']:
        status = 'Supported' + ('' if rec_for else ' (statements only)')
    elif items['against']:
        status = 'Not supported' + ('' if rec_ag else ' (statements only)')
    else:
        status = 'No evidence yet'
    return {'claim_no': claim_no, 'claim': c['claim'], **items, 'lean_for': round(100 * lean), 'certainty': round(100 * certainty),
            'status': status, 'open_gaps': open_gaps}

def all_claims(data, cid, facts, gap_rev):
    return [v for v in (claim_view(data, cid, n, facts, gap_rev) for n in sorted(data['claims'].get(cid, {}))) if v]

def claim_sentence(cv):
    lean = cv['lean_for']
    if not cv['for'] and not cv['against']:
        d = 'There is no recorded evidence yet.'
    elif lean >= 75:
        d = f"The recorded evidence leans towards this ({lean}% of the weight)."
    elif lean <= 25:
        d = f"The recorded evidence leans against this ({100 - lean}% of the weight)."
    else:
        d = f"The recorded evidence is mixed ({lean}% for, {100 - lean}% against)."
    if cv['open_gaps']:
        d += f" {cv['open_gaps']} gap(s) still open."
    return d

def gaps_table(claims):
    return [{'claim': c['claim'], 'gap': g['reason'], 'record needed': g['record'], 'facts': ', '.join(g['facts']),
             'received': g['received'], 'gap_key': g['gap_key']} for c in claims for g in c['gap']]

def next_steps(data, cid, facts, claims):
    usable = [f for f in facts if f['usable']]
    out, seen = [], set()
    for c, kws, step, owner, rec in data['steps']:
        if c != cid or step in seen:
            continue
        hits = [f['fact_id'] for f in usable if any(k in _n(f['quote']) for k in kws)]
        if hits:
            seen.add(step)
            out.append({'step': step, 'owner': owner, 'record needed': rec, 'facts': ', '.join(hits[:3])})
    for g in gaps_table(claims):
        if not g['received'] and not any(g['record needed'] and g['record needed'].lower() in s['record needed'].lower() for s in out):
            out.append({'step': f"Obtain: {g['record needed']}", 'owner': 'Case owner', 'record needed': g['record needed'], 'facts': g['facts']})
    return out

# ================================================================ confidence
VER_W = {'verified': 1.0, 'pending': 0.4, 'disputed': 0.2, 'rejected': 0.0}
DEC_W = {'accept': 1.0, 'pending': 0.4, 'reject': 0.0}

def band(x):
    return 'High' if x >= 80 else 'Medium' if x >= 55 else 'Low'

def link_confidence(link, fact):
    parts = {'match': link['match'], 'evidence': REL_W.get(fact.get('reliability'), 1.0 if fact['kind'] == 'documented' else 0.55),
             'verification': VER_W.get(fact['status'], 0.4), 'review': DEC_W.get(link['decision'], 0.4)}
    score = 100 * (0.30 * parts['match'] + 0.20 * parts['evidence'] + 0.30 * parts['verification'] + 0.20 * parts['review'])
    return min(95, round(score)), parts

def law_scores(data, cid, facts, links):
    by_key = {f['key']: f for f in facts}
    rows = []
    for lid in case_law_ids(data, cid):
        ls = [l for l in links if l['law_id'] == lid and l['decision'] != 'reject']
        if not ls:
            ex = [f['fact_id'] for f in facts if not f['allowed'] and f['excluded_law'] == lid]
            rows.append({'law_id': lid, 'law': law_label(data, lid), 'primary': lid in data['cases'][cid]['laws'],
                         'confidence': None if ex else 0, 'band': 'Data rule' if ex else 'None', 'facts': ', '.join(ex),
                         'basis': (f"Applied to keep {len(ex)} fact(s) out of the record (allowed-facts rule)." if ex
                                   else 'No usable facts linked yet.'), 'accepted': 0})
            continue
        sc = [link_confidence(l, by_key[l['fact_key']])[0] for l in ls]
        score = min(95, round(sum(sc) / len(sc)) + min(6, 2 * (len(sc) - 1)))   # average of all links, small bonus for corroboration
        fs = [by_key[l['fact_key']] for l in ls]
        rec = sum(f['kind'] == 'documented' for f in fs); ver = sum(f['status'] == 'verified' for f in fs)
        acc = sum(l['decision'] == 'accept' for l in ls)
        rows.append({'law_id': lid, 'law': law_label(data, lid), 'primary': lid in data['cases'][cid]['laws'], 'confidence': score,
                     'band': band(score), 'facts': ', '.join(sorted({f['fact_id'] for f in fs}, key=lambda x: int(x[1:]))),
                     'basis': f'{len(fs)} fact(s): {rec} from records, {ver} verified; {acc} link(s) accepted by reviewer.', 'accepted': acc})
    return sorted(rows, key=lambda r: (-r['primary'], -(r['confidence'] or 0)))

def readiness(facts, links, claims):
    allowed = [f for f in facts if f['allowed']]
    checked = sum(f['status'] in ('verified', 'rejected') for f in allowed) / len(allowed) if allowed else 0
    gaps = [g for c in claims for g in c['gap']]
    closed = sum(g['received'] for g in gaps) / len(gaps) if gaps else 1
    reviewed = sum(l['decision'] != 'pending' for l in links) / len(links) if links else 0
    score = round(100 * (0.4 * checked + 0.3 * closed + 0.3 * reviewed))
    return score, {'facts checked': round(100 * checked), 'gaps closed': round(100 * closed), 'law links reviewed': round(100 * reviewed)}

# ================================================================ timeline + summaries
MONTHS = 'january february march april may june july august september october november december'.split()
DATE_RE = re.compile(r'(\d{1,2}) (' + '|'.join(m.capitalize() for m in MONTHS) + r') (\d{4})')
TIME_RE = re.compile(r'\b(\d{2}):(\d{2})(?::\d{2})?\b')

def timeline(case, facts):
    rows, last = [], {}
    all_dates = [d for v in case['sources'].values() for d in DATE_RE.findall(v[2])]
    dkey = lambda d: (int(d[2]), MONTHS.index(d[1].lower()) + 1, int(d[0]))
    case_date = max((dkey(d) for d in all_dates), default=None)
    for f in facts:
        if not f['usable']:
            continue
        sid, q = f['source_id'], f['quote']
        d = DATE_RE.search(q)
        if d:
            last[sid] = dkey((d.group(1), d.group(2), d.group(3)))
        t = TIME_RE.search(q)
        if not d and not t:
            continue
        dk = last.get(sid)
        if not dk:
            ds = DATE_RE.findall(case['sources'][sid][2])
            dk = dkey(ds[0]) if ds else case_date
        if not dk:
            continue
        hm = (int(t.group(1)), int(t.group(2))) if t else (99, 99)
        rows.append({'when': f'{dk[2]:02d}/{dk[1]:02d}/{dk[0]}' + (f' {hm[0]:02d}:{hm[1]:02d}' if t else ''), 'sort': dk + hm,
                     'fact_id': f['fact_id'], 'fact': f['text'], 'source': sid, 'kind': f['kind'], 'status': f['status']})
    return sorted(rows, key=lambda r: r['sort'])

def short_summary(case, facts, claims):
    usable = [f for f in facts if f['usable']]
    src = len({f['source_id'] for f in usable})
    rec = sum(f['kind'] == 'documented' for f in usable)
    lines = [case['headline'],
             f"Recorded so far: {len(usable)} usable facts from {src} sources ({rec} from records, {len(usable) - rec} from statements)."]
    for c in claims:
        lines.append(f"• {c['claim']} — {claim_sentence(c)}")
    return lines

SUMMARY_SYSTEM = """You write a short neutral case summary for a {role}. You never decide whether a crime, breach or error happened.
Output JSON: {{"story": [{{"sentence": "...", "facts": ["F1"]}}]}}. 3 to 6 sentences in time order using only the facts given,
each citing fact ids; attribute claims ("the customer says"). Never say anyone is guilty, liable, negligent or at fault."""
ROLES = {'court': 'court case officer', 'hospital': 'patient-safety and operations reviewer'}

def ai_story(case, facts, key, model):
    usable = [f for f in facts if f['usable']]
    out, note = groq_json(key, model, SUMMARY_SYSTEM.format(role=ROLES.get(case['domain'], 'reviewer')),
                          'Facts:\n' + '\n'.join(f"[{f['fact_id']}] ({f['status']}) {f['text']}" for f in usable))
    if not isinstance(out, dict):
        return None, note
    ids = {f['fact_id'] for f in usable}
    story = [s for s in out.get('story') or [] if s.get('facts') and all(i in ids for i in s['facts'])
             and not has_words(s.get('sentence', ''), VERDICT_WORDS)]
    return (story, 'ok') if story else (None, 'no usable sentences')

# ================================================================ argument (for / against) AI re-check
ARG_SYSTEM = """You help a reviewer weigh recorded facts for and against ONE neutral claim. You never decide the claim.
Output JSON: {"for": [{"facts": ["F1"], "reason": "..."}], "against": [...], "gap": [{"facts": [], "reason": "...", "record": "record that would close it"}]}
Each reason is one short neutral sentence. Never say the claim is true, false or proven, or that anyone is guilty, lying or liable.
Use only the fact ids given."""

def ai_claim(claim, facts, key, model):
    usable = [f for f in facts if f['usable']]
    out, note = groq_json(key, model, ARG_SYSTEM, f'Claim: {claim}\n\nFacts:\n' +
                          '\n'.join(f"[{f['fact_id']}] ({f['kind']}, {f['status']}) {f['text']}" for f in usable))
    if not isinstance(out, dict):
        return None, note
    ids = {f['fact_id']: f for f in usable}
    res = {'claim_no': 0, 'claim': claim}
    for k in ('for', 'against', 'gap'):
        res[k] = []
        for it in out.get(k) or []:
            fs = [i for i in it.get('facts', []) if i in ids]
            if (k != 'gap' and not fs) or has_words(it.get('reason', ''), VERDICT_WORDS):
                continue
            res[k].append({'facts': fs, 'reason': str(it.get('reason', '')), 'record': str(it.get('record', '')),
                           'kinds': sorted({ids[i]['kind'] for i in fs}), 'parties': sorted({ids[i]['party'] or 'record' for i in fs}),
                           'gap_key': 'ai|' + claim + '|' + str(it.get('reason', '')), 'received': False})
    w = {i: weigh_fact(f) for i, f in ids.items()}
    fw = sum(max([w.get(i, 0) for i in it['facts']] or [0]) for it in res['for'])
    aw = sum(max([w.get(i, 0) for i in it['facts']] or [0]) for it in res['against'])
    res['lean_for'] = round(100 * fw / (fw + aw)) if fw + aw else 50
    res['open_gaps'] = len(res['gap'])
    res['certainty'] = round(100 * (fw + aw) / (fw + aw + res['open_gaps'])) if fw + aw else 0
    res['status'] = 'Disputed' if res['for'] and res['against'] else 'Supported' if res['for'] else 'Not supported' if res['against'] else 'No evidence yet'
    return res, 'ok'

# ================================================================ graphs
def _safe_json(x):
    return json.dumps(x).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')

def _wrap(s, n):
    words, lines, cur = str(s).split(), [], ''
    for w in words:
        if len(cur) + len(w) + 1 > n and cur:
            lines.append(cur); cur = w
        else:
            cur = (cur + ' ' + w).strip()
    return '\n'.join(lines + [cur])

COL = {'central': '#534AB7', 'case': '#26215C', 'party': '#D4537E', 'source': '#888780', 'verified': '#3B6D11', 'pending': '#378ADD',
       'disputed': '#BA7517', 'rejected': '#B4B2A9', 'excluded': '#E24B4A', 'law': '#854F0B', 'gap': '#EF9F27'}

def entity_graph(cid, case, data, facts, links, claims):
    central = case['central']
    N, E = [], []
    def node(i, label, color, size=14, title='', shape='dot', font=None, **kw):
        N.append({'id': i, 'label': label, 'title': title or label, 'shape': shape, 'size': size,
                  'color': color, 'font': font or {'size': 13, 'color': '#111', 'strokeWidth': 3, 'strokeColor': '#fff'}, **kw})
    node('CENTRAL', f"{central['type']}\n{central['name']}", COL['central'], 42, f"{central['type']}: {central['name']}", 'star',
         {'size': 16, 'color': '#26215C', 'strokeWidth': 4, 'strokeColor': '#fff'}, x=0, y=0, fixed=True)
    node('CASE', f"{cid}\n{case['type']}", COL['case'], 22, case['title'], 'diamond')
    E.append({'from': 'CENTRAL', 'to': 'CASE', 'label': 'HAS_CASE', 'width': 3})
    central_role = next((r for r, rel in case['relations'].items() if rel == 'central'), None)
    for role, name in case['parties'].items():
        if role == central_role:
            continue
        node('P:' + role, f'{role}\n{name}', COL['party'], 18, f"{role}: {name} ({case['relations'].get(role, '')})")
        E.append({'from': 'CENTRAL', 'to': 'P:' + role, 'label': case['relations'].get(role, 'related').upper().replace(' ', '_'), 'dashes': True})
    for sid, v in case['sources'].items():
        node('S:' + sid, f'{sid} {v[0]}', COL['source'], 13, f'{v[0]} ({v[1]})')
        p = v[3] if len(v) > 3 else ''
        frm = 'CENTRAL' if p and p == central_role else ('P:' + p if p in case['parties'] else 'CASE')
        E.append({'from': frm, 'to': 'S:' + sid, 'label': 'GAVE' if v[1] == 'stated' else 'RECORD'})
    for f in facts:
        color = COL['excluded'] if not f['allowed'] else COL.get(f['status'], COL['pending'])
        tag = 'excluded' if not f['allowed'] else f['status']
        node('F:' + f['key'], f['fact_id'], color, 10 if tag in ('excluded', 'rejected') else 12, f"{f['fact_id']} [{tag}] {f['text']}",
             shape='triangle' if f['kind'] == 'documented' else 'dot')
        E.append({'from': 'S:' + f['source_id'], 'to': 'F:' + f['key'], 'label': 'EXCLUDED' if not f['allowed'] else '',
                  'dashes': not f['usable']})
    by_key = {f['key']: f for f in facts}
    for l in links:
        if l['decision'] == 'reject':
            continue
        lid = 'L:' + l['law_id']
        if lid not in {n['id'] for n in N}:
            r = law_row(data, l['law_id'])
            node(lid, _wrap(f"{r['law_name'].split('(')[0].strip()} {('Art. ' + str(r['article_no'])) if str(r['article_no'])[:1].isdigit() else ''}", 22),
                 {'background': '#FAEEDA', 'border': COL['law']}, 14, law_label(data, l['law_id']), 'box',
                 {'size': 12, 'color': '#412402'})
        conf = link_confidence(l, by_key[l['fact_key']])[0]
        E.append({'from': 'F:' + l['fact_key'], 'to': lid, 'label': f"{'ACCEPTED' if l['decision'] == 'accept' else 'CHECK'} {conf}%",
                  'dashes': l['decision'] != 'accept', 'color': {'color': COL['verified'] if l['decision'] == 'accept' else '#bbb'}})
    for c in claims:
        for i, g in enumerate(c['gap']):
            if g['received']:
                continue
            gid = f"G:{c['claim_no']}:{i}"
            node(gid, _wrap('Needs: ' + (g['record'] or g['reason']), 26), {'background': '#FFF4E0', 'border': COL['gap']}, 12,
                 g['reason'], 'box', {'size': 11, 'color': '#633806'})
            E.append({'from': 'CASE', 'to': gid, 'label': 'GAP', 'dashes': True, 'color': {'color': COL['gap']}})
    return N, E

def graph_html(N, E, height=640, legend=True):
    lg = ''
    if legend:
        items = [('Central', COL['central']), ('Party', COL['party']), ('Source', COL['source']), ('Verified fact', COL['verified']),
                 ('Pending fact', COL['pending']), ('Disputed', COL['disputed']), ('Excluded', COL['excluded']), ('Law / policy', COL['law']),
                 ('Gap: record needed', COL['gap'])]
        lg = ("<div style='font:13px system-ui,Arial;color:#333;margin-bottom:6px'>" +
              ''.join(f"<span style='margin-right:12px;white-space:nowrap'><span style='display:inline-block;width:10px;height:10px;"
                      f"border-radius:50%;background:{c};margin-right:4px'></span>{k}</span>" for k, c in items) +
              " <span style='color:#666'>▲ record · ● statement · hover for text</span></div>")
    edges = [{**e, 'arrows': 'to', 'font': {'size': 10, 'color': '#555', 'strokeWidth': 3, 'strokeColor': '#ffffff'},
              'color': e.get('color') or {'color': '#bbb'}} for e in E]
    return f"""{lg}<div id='g' style='height:{height}px;border:1px solid #ddd;border-radius:10px;background:#fff'></div>
<script src='https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js'></script>
<script>
const net = new vis.Network(document.getElementById('g'), {{nodes: new vis.DataSet({_safe_json(N)}), edges: new vis.DataSet({_safe_json(edges)})}}, {{
  edges: {{smooth: {{type: 'continuous'}}, width: 1}},
  physics: {{solver: 'forceAtlas2Based', forceAtlas2Based: {{gravitationalConstant: -90, springLength: 110, centralGravity: 0.02}},
             stabilization: {{iterations: 250}}}},
  interaction: {{hover: true, tooltipDelay: 100}}
}});
net.once('stabilizationIterationsDone', () => {{ net.setOptions({{physics: false}}); net.fit(); }});
new ResizeObserver(() => net.fit()).observe(document.getElementById('g'));
setTimeout(() => net.fit(), 800); setTimeout(() => net.fit(), 2500);
</script>"""

def argument_graph(cv, facts):
    text = {f['fact_id']: f['text'] for f in facts}
    kinds = {f['fact_id']: f['kind'] for f in facts}
    N = [{'id': 'C', 'label': _wrap(cv['claim'], 34), 'shape': 'box', 'x': 0, 'y': 0, 'color': '#EEEDFE',
          'font': {'size': 15, 'color': '#26215C'}, 'margin': 12}]
    E = []
    def side(items, x, color, fill, dark, prefix):
        for i, it in enumerate(items):
            ks = {kinds.get(f) for f in it['facts']}
            tag = 'record' if ks == {'documented'} else 'statement' if ks == {'stated'} else 'mixed'
            N.append({'id': f'{prefix}{i}', 'label': f"{', '.join(it['facts'])} · {tag}\n" + _wrap(it['reason'], 34),
                      'title': ' | '.join(text.get(f, '') for f in it['facts']), 'shape': 'box', 'x': x, 'y': (i - (len(items) - 1) / 2) * 105,
                      'color': {'background': fill, 'border': color}, 'borderWidth': 2 if tag == 'record' else 1,
                      'shapeProperties': {'borderDashes': False if tag == 'record' else [4, 3]},
                      'font': {'size': 13, 'color': dark, 'align': 'left'}, 'margin': 8, 'widthConstraint': {'maximum': 260}})
            E.append({'from': f'{prefix}{i}', 'to': 'C', 'color': {'color': color}, 'width': 2 if tag == 'record' else 1.2, 'arrows': 'to'})
    side(cv['for'], -420, '#1D9E75', '#E1F5EE', '#04342C', 'F')
    side(cv['against'], 420, '#E24B4A', '#FCEBEB', '#501313', 'A')
    gy = max(200, 60 * max(len(cv['for']), len(cv['against']), 1))
    for i, g in enumerate(cv['gap']):
        N.append({'id': f'G{i}', 'label': _wrap(('✓ Received: ' if g['received'] else 'Gap: ') + g['reason'] +
                                               (f"\nRecord needed: {g['record']}" if g.get('record') else ''), 34),
                  'shape': 'box', 'x': (i - (len(cv['gap']) - 1) / 2) * 320, 'y': gy,
                  'color': '#EAF3DE' if g['received'] else '#FAEEDA', 'font': {'size': 12, 'color': '#27500A' if g['received'] else '#633806'}, 'margin': 8})
        E.append({'from': 'C', 'to': f'G{i}', 'dashes': True, 'color': {'color': '#BA7517'}, 'arrows': 'to'})
    return N, E

def argument_html(N, E, height=600):
    return f"""<div style='font:13px system-ui,Arial;color:#333;margin-bottom:6px;display:flex;justify-content:space-between'>
<span style='color:#0F6E56'>◀ Supports the claim</span><span>Solid border = record · dashed = a person's statement</span><span style='color:#A32D2D'>Goes against ▶</span></div>
<div id='a' style='height:{height}px;border:1px solid #ddd;border-radius:10px;background:#fff'></div>
<script src='https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js'></script>
<script>
const net = new vis.Network(document.getElementById('a'), {{nodes: new vis.DataSet({_safe_json(N)}), edges: new vis.DataSet({_safe_json(E)})}},
  {{physics: false, edges: {{smooth: false}}, interaction: {{hover: true}}}});
net.once('afterDrawing', () => net.fit({{animation: false}}));
new ResizeObserver(() => net.fit()).observe(document.getElementById('a'));
</script>"""

# ================================================================ final summary + report
def connections(cid, case, facts, links, data, limit=8):
    """Plain-language paths: central -> party -> source -> fact -> law."""
    by_key = {f['key']: f for f in facts}
    out = []
    for l in sorted(links, key=lambda l: -link_confidence(l, by_key[l['fact_key']])[0]):
        if l['decision'] == 'reject':
            continue
        f = by_key[l['fact_key']]
        src = case['sources'][f['source_id']]
        who = f['party'] or 'record'
        conf = link_confidence(l, f)[0]
        out.append({'path': f"{case['central']['name']} → {who} → {f['source_id']} {src[0]} → {f['fact_id']} → {law_label(data, l['law_id'])}",
                    'why': l['why'], 'confidence': conf, 'band': band(conf), 'decision': l['decision']})
        if len(out) >= limit:
            break
    return out

def clinical_evidence(case, facts):
    return [r for r in timeline(case, facts) if r['kind'] == 'documented']

def report_html(cid, case, data, facts, links, claims, laws, steps, ready, signoff, today, story=None):
    e = lambda x: H.escape(str(x))
    usable = [f for f in facts if f['usable']]
    final = [f for f in usable if f['status'] == 'verified']
    rows_f = ''.join(f"<tr><td>{f['fact_id']}</td><td>{f['status']}{' (edited)' if f['edited'] else ''}</td><td>{f['kind']}</td>"
                     f"<td>{f['source_id']} {e(case['sources'][f['source_id']][0])}</td><td>{e(f['text'])}</td></tr>" for f in usable)
    rows_x = ''.join(f"<tr><td>{f['fact_id']}</td><td>{e(f['excluded_reason'])}</td><td>{e(f['excluded_law'])}</td></tr>"
                     for f in facts if not f['allowed'])
    rows_l = ''.join(f"<tr><td>{e(r['law'])}</td><td>{(str(r['confidence']) + '%') if r['confidence'] is not None else 'n/a'} ({r['band']})</td><td>{e(r['facts'])}</td><td>{e(r['basis'])}</td></tr>" for r in laws)
    rows_c = ''.join(f"<tr><td>{e(c['claim'])}</td><td>{e(c['status'])}</td><td>{c['lean_for']}% for</td><td>{c['certainty']}%</td>"
                     f"<td>{e(claim_sentence(c))}</td></tr>" for c in claims)
    rows_g = ''.join(f"<tr><td>{e(g['gap'])}</td><td>{e(g['record needed'])}</td><td>{'received' if g['received'] else 'open'}</td></tr>"
                     for g in gaps_table(claims))
    rows_s = ''.join(f"<tr><td>{i}</td><td>{e(s['step'])}</td><td>{e(s['owner'])}</td><td>{e(s['record needed'])}</td></tr>" for i, s in enumerate(steps, 1))
    conn = ''.join(f"<li>{e(c['path'])} <small>({c['confidence']}%, {c['decision']})</small><br><small>{e(c['why'])}</small></li>"
                   for c in connections(cid, case, facts, links, data))
    st = ' '.join(e(s['sentence']) + f" <small>[{', '.join(s['facts'])}]</small>" for s in (story or []))
    ev = ''
    if case['domain'] == 'hospital' and case['central']['type'] == 'Patient':
        ev = ('<h2>Evidence report for doctors (records only, time order)</h2><table><tr><th>When</th><th>Record</th><th>Fact</th></tr>' +
              ''.join(f"<tr><td>{r['when']}</td><td>{r['source']}</td><td>{e(r['fact'])}</td></tr>" for r in clinical_evidence(case, facts)) + '</table>')
    so = signoff or {}
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{cid} final summary</title><style>
body{{font-family:system-ui,Arial;max-width:1050px;margin:24px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;width:100%;margin:8px 0 20px}}td,th{{border:1px solid #ccc;padding:6px;vertical-align:top;font-size:14px}}
th{{background:#f3f3f3;text-align:left}}.note{{background:#fff4d6;padding:10px;border-radius:6px}}.final{{background:#EEEDFE;padding:12px;border-radius:6px;font-weight:600}}</style></head><body>
<h1>{cid}: {e(case['title'])}</h1>
<p>{e(case['type'])} · {e(case['central']['type'])}: {e(case['central']['name'])} · priority {e(case['priority'])} · generated {today}</p>
<p class='final'>{HUMAN_FINAL}</p>
<p>{e(case['headline'])}</p>{('<p>' + st + '</p>') if st else ''}
<h2>Readiness to close: {ready[0]}%</h2><p>{e(', '.join(f'{k} {v}%' for k, v in ready[1].items()))}</p>
<h2>Final facts ({len(final)} verified of {len(usable)} usable)</h2><table><tr><th>ID</th><th>Status</th><th>Kind</th><th>Source</th><th>Fact</th></tr>{rows_f}</table>
<h2>Laws and confidence</h2><table><tr><th>Law / policy</th><th>Confidence</th><th>Facts</th><th>Basis</th></tr>{rows_l}</table>
<h2>How it connects</h2><ul>{conn}</ul>
<h2>Claims compared</h2><table><tr><th>Claim</th><th>Status</th><th>Lean</th><th>Certainty</th><th>Summary</th></tr>{rows_c}</table>
<h2>Gaps and records needed</h2><table><tr><th>Gap</th><th>Record needed</th><th>Status</th></tr>{rows_g}</table>
<h2>Hints to close the case</h2><table><tr><th>#</th><th>Step</th><th>Owner</th><th>Record</th></tr>{rows_s}</table>
{ev}
<h2>Facts not allowed</h2><table><tr><th>ID</th><th>Reason</th><th>Law</th></tr>{rows_x}</table>
<h2>Reviewer decision</h2><p>Reviewer: {e(so.get('reviewer', ''))}<br>Decision: {e(so.get('decision', 'not yet recorded'))}<br>
Confirmed as a human decision: {'yes' if so.get('confirmed') else 'no'}</p>
<p class='note'>Synthetic demo. Law rows are plain-English summaries with real law names and article numbers; check the official text.
Confidence scores measure how well recorded evidence supports a link, not the probability that anyone is at fault.</p>
</body></html>"""

# ================================================================ v3: brief, assessment, key facts, conflicts, EOSB, roles, options
REL_SHORT = {'official record': 'official record', 'independent': 'independent', 'party record': 'party record', 'interested party': 'interested party'}

def short_text(f, case, n=16):
    """About n words: who/what + the quote, trimmed. The full quote stays available on hover/expander."""
    label = case['sources'].get(f['source_id'], [''])[0]
    words = f['quote'].split()
    q = ' '.join(words[:n]) + (' …' if len(words) > n else '')
    who = (f['party'] or label) if f['kind'] == 'stated' else label
    return f"{who}: {q}"

def assess(cv, facts):
    """Evidence-based view on one claim. Not a decision. Returns verdict, confidence and a 1-2 sentence reason."""
    by = {f['fact_id']: f for f in facts}
    def strong(items):
        return sum(1 for it in items for i in it['facts'][:1] if by.get(i) and by[i]['reliability'] in ('official record', 'independent'))
    if not cv['for'] and not cv['against']:
        return {'verdict': 'Unclear', 'confidence': 'Low', 'text': 'No recorded evidence yet.', 'icon': '⚪'}
    lean = cv['lean_for']
    if lean >= 70:
        verdict, side, other = 'Most likely yes', cv['for'], cv['against']
    elif lean <= 30:
        verdict, side, other = 'Most likely not', cv['against'], cv['for']
    else:
        verdict, side, other = 'Unclear', cv['for'], cv['against']
    s_strong, o_strong = strong(side), strong(other)
    side_rel = {by[i]['reliability'] for it in side for i in it['facts'] if i in by}
    only_word = verdict != 'Unclear' and side_rel and side_rel <= {'interested party'}
    if only_word:
        verdict = 'Unclear'
    if verdict == 'Unclear':
        conf = 'Low'
    elif s_strong >= 2 and o_strong == 0 and cv['open_gaps'] <= 1:
        conf = 'High'
    elif s_strong >= 1:
        conf = 'Medium'
    else:
        conf = 'Low'
    rank = lambda it: -max([weigh_fact(by[i]) for i in it['facts'] if i in by] or [0])
    because = [it['reason'].rstrip('.') for it in sorted(side, key=rank)[:2]]
    but = [it['reason'].rstrip('.') for it in sorted(other, key=rank)[:1]]
    settle = next((g['record'] for g in cv['gap'] if not g['received'] and g.get('record')), '')
    txt = ('Rests only on what an interested party says. ' if only_word else '') + (('Because: ' + '; '.join(because) + '.') if because else '')
    if but:
        txt += ' But: ' + but[0] + '.'
    if settle:
        txt += f' To settle it: {settle}.'
    icon = {'Most likely yes': '🟢', 'Most likely not': '🔴', 'Unclear': '🟠'}[verdict]
    return {'verdict': verdict, 'confidence': conf, 'text': txt.strip(), 'icon': icon}

def conflicts_view(data, cid, case, facts):
    usable = [f for f in facts if f['usable']]
    out = []
    for c, point, ka, kb in data.get('conflicts', []):
        if c != cid:
            continue
        a = [f for f in usable if any(k in _n(f['quote']) for k in ka)][:2]
        b = [f for f in usable if any(k in _n(f['quote']) for k in kb)][:2]
        if not a or not b:
            continue
        wa, wb = max(weigh_fact(f) for f in a), max(weigh_fact(f) for f in b)
        stronger = 'A' if wa > wb * 1.2 else 'B' if wb > wa * 1.2 else '='
        out.append({'point': point,
                    'side_a': '; '.join(short_text(f, case, 14) for f in a), 'a_ids': [f['fact_id'] for f in a],
                    'a_rel': ', '.join(sorted({f['reliability'] for f in a})),
                    'side_b': '; '.join(short_text(f, case, 14) for f in b), 'b_ids': [f['fact_id'] for f in b],
                    'b_rel': ', '.join(sorted({f['reliability'] for f in b})),
                    'stronger': stronger})
    return out

def key_facts(facts, claims, conflicts, case, n=5):
    usable = {f['fact_id']: f for f in facts if f['usable']}
    score, why = {}, {}
    for cv in claims:
        for side in ('for', 'against'):
            for it in cv[side]:
                for i in it['facts'][:1]:
                    if i in usable:
                        score[i] = score.get(i, 0) + 1 + weigh_fact(usable[i])
                        why.setdefault(i, it['reason'])
    for c in conflicts:
        for i in c['a_ids'] + c['b_ids']:
            if i in usable:
                score[i] = score.get(i, 0) + 1.5
                why.setdefault(i, c['point'])
    top = sorted(score, key=lambda i: -score[i])[:n]
    return [{'id': i, 'key point': why[i], 'source': f"{usable[i]['source_id']} · {usable[i]['reliability']}",
             'status': usable[i]['status'], 'quote': usable[i]['quote']} for i in sorted(top, key=lambda x: int(x[1:]))]

def eosb_estimate(basic, start, end):
    """Art. 51 estimate: 21 days' basic per year for the first 5 years, 30 days after, pro rata, capped at 24 months' basic."""
    try:
        basic = float(basic); s = pd.Timestamp(start); e = pd.Timestamp(end)
    except Exception:
        return None
    years = (e - s).days / 365.0
    if years < 1:
        return {'years': round(years, 2), 'amount': 0.0, 'note': 'Less than one year of service: no end-of-service benefit.'}
    daily = basic / 30
    first = min(years, 5) * 21 * daily
    later = max(0, years - 5) * 30 * daily
    amt = min(first + later, 24 * basic)
    return {'years': round(years, 2), 'daily': round(daily, 2), 'first': round(first), 'later': round(later), 'amount': round(amt),
            'note': 'Estimate on basic wage per Art. 51 (21 days/year for 5 years, 30 days after, cap 2 years). Check the official text.'}

ROLES_BY_DOMAIN = {
 'court': {"Customer's lawyer": ["lawyer", "representative", "customer"], 'Judge / case officer': ['court', 'case officer', 'expert', 'mohre'],
           'Investigator': ['officer', 'investigator', 'bank', 'e-crime']},
 'hospital': {'Quality & patient-safety lead': ['quality', 'patient-safety', 'committee', 'informatics', 'engineering', 'infection'],
              'Treating doctor / nurse': ['doctor', 'nurse', 'pharmacist', 'family', 'liaison'],
              'HR / operations manager': ['hr', 'manager', 'director', 'cssd', 'education']},
}

def order_steps(steps, domain, role):
    kws = ROLES_BY_DOMAIN.get(domain, {}).get(role, [])
    mine = lambda s: any(k in s['owner'].lower() for k in kws)
    return sorted(steps, key=lambda s: (not mine(s),)), [s for s in steps if mine(s)]

def options_view(data, cid, facts):
    usable = [f for f in facts if f['usable']]
    out = []
    for c, no, opt, kf, ka, cons in data.get('options', []):
        if c != cid:
            continue
        fs = [f for f in usable if kf and any(k in _n(f['quote']) for k in kf)]
        ag = [f for f in usable if ka and any(k in _n(f['quote']) for k in ka)]
        wf, wa = sum(weigh_fact(f) for f in fs), sum(weigh_fact(f) for f in ag)
        fit = 'Strong' if wf >= 1.8 and wa < 0.6 else 'Moderate' if wf > wa else 'Weak'
        out.append({'no': no, 'option': opt, 'facts for': ', '.join(f['fact_id'] for f in fs) or '—',
                    'facts against': ', '.join(f['fact_id'] for f in ag) or '—', 'evidence fit': fit, 'consequence': cons})
    return sorted(out, key=lambda o: o['no'])

def disputed_points(claims, conflicts):
    pts = [c['point'] for c in conflicts]
    if not pts:
        pts = [cv['claim'].rstrip('.') for cv in claims if cv['for'] and cv['against']]
    return pts

def brief(case, facts, claims, conflicts, steps, role):
    usable = [f for f in facts if f['usable']]
    gaps = [g for cv in claims for g in cv['gap'] if not g['received'] and g.get('record')]
    seen, missing = set(), []
    for g in gaps:
        if g['record'] not in seen:
            seen.add(g['record']); missing.append(g['record'])
    ordered, mine = order_steps(steps, case['domain'], role)
    return {'happened': case['headline'], 'disputed': disputed_points(claims, conflicts)[:3], 'missing': missing[:3],
            'stake': case.get('stake', ''), 'deadline': case.get('deadline', ''),
            'next': (mine or ordered)[:2], 'counts': (len(usable), sum(f['kind'] == 'documented' for f in usable))}

ASSESS_SYSTEM = """You give a careful, evidence-based view for a reviewer on each claim. It is an assessment of the evidence, not a decision.
Output JSON: {"assessments": [{"claim_no": 1, "verdict": "Most likely yes"|"Most likely not"|"Unclear", "confidence": "High"|"Medium"|"Low",
"text": "one or two short sentences citing fact ids in brackets"}]}
Weigh official records and independent sources above interested parties. Never say anyone is guilty, liable, negligent, lying or at
fault, and never call anything proven. Use only the facts given."""

def ai_assess(claims, facts, key, model):
    usable = [f for f in facts if f['usable']]
    user = ('Claims:\n' + '\n'.join(f"{c['claim_no']}. {c['claim']}" for c in claims) + '\n\nFacts:\n' +
            '\n'.join(f"[{f['fact_id']}] ({f['reliability']}, {f['status']}) {f['quote']}" for f in usable))
    out, note = groq_json(key, model, ASSESS_SYSTEM, user)
    if not isinstance(out, dict):
        return None, note
    ok = {}
    ids = {f['fact_id'] for f in usable}
    for a in out.get('assessments') or []:
        t = str(a.get('text', ''))
        cited = re.findall(r'F\d+', t)
        if has_words(t, VERDICT_WORDS) or not cited or any(c not in ids for c in cited):
            continue
        v = a.get('verdict') if a.get('verdict') in ('Most likely yes', 'Most likely not', 'Unclear') else 'Unclear'
        ok[int(a.get('claim_no', 0))] = {'verdict': v, 'confidence': a.get('confidence') if a.get('confidence') in ('High', 'Medium', 'Low') else 'Low',
                                         'text': t, 'icon': {'Most likely yes': '🟢', 'Most likely not': '🔴', 'Unclear': '🟠'}[v], 'by': 'AI'}
    return (ok, 'ok') if ok else (None, 'no usable assessments')

def brief_html(b, assessments, claims, conflicts):
    e = lambda x: H.escape(str(x))
    a = ''.join(f"<li>{assessments[c['claim_no']]['icon']} <b>{e(c['claim'])}</b> — {e(assessments[c['claim_no']]['verdict'])} "
                f"({e(assessments[c['claim_no']]['confidence'])} confidence). {e(assessments[c['claim_no']]['text'])}</li>" for c in claims)
    k = ''.join(f"<li><b>{e(c['point'])}</b>: {e(c['side_a'])} <i>vs</i> {e(c['side_b'])}</li>" for c in conflicts)
    return (f"<h2>Case brief</h2><p><b>What happened:</b> {e(b['happened'])}<br><b>Disputed:</b> {e('; '.join(b['disputed']) or 'nothing major')}<br>"
            f"<b>Missing:</b> {e('; '.join(b['missing']) or 'no open records')}<br><b>At stake:</b> {e(b['stake'])}<br><b>Deadline:</b> {e(b['deadline'])}</p>"
            f"<h2>Assessment of the evidence (not a decision)</h2><ul>{a}</ul>" + (f"<h2>Key conflicts</h2><ul>{k}</ul>" if k else ''))

def report_v3(cid, case, data, facts, links, claims, laws, steps, ready, b, assessments, conflicts, options, chosen, signoff, audit, today, role):
    e = lambda x: H.escape(str(x))
    usable = [f for f in facts if f['usable']]
    final = [f for f in usable if f['status'] == 'verified']
    kf = key_facts(facts, claims, conflicts, case)
    rows_k = ''.join(f"<tr><td>{k['id']}</td><td>{e(k['key point'])}</td><td>{e(k['source'])}</td><td>{k['status']}</td></tr>" for k in kf)
    rows_f = ''.join(f"<tr><td>{f['fact_id']}</td><td>{f['status']}</td><td>{e(f['reliability'])}</td><td>{e(short_text(f, case, 20))}</td></tr>" for f in usable)
    rows_l = ''.join(f"<tr><td>{e(r['law'])}</td><td>{(str(r['confidence']) + '%') if r['confidence'] is not None else 'n/a'} ({r['band']})</td>"
                     f"<td>{e(r['facts'])}</td></tr>" for r in laws)
    rows_o = ''.join(f"<tr><td>{'✔' if o['option'] in chosen else ''}</td><td>{e(o['option'])}</td><td>{o['evidence fit']}</td>"
                     f"<td>{e(o['facts for'])}</td><td>{e(o['facts against'])}</td><td>{e(o['consequence'])}</td></tr>" for o in options)
    rows_s = ''.join(f"<li>{e(s['step'])} — <i>{e(s['owner'])}</i>{(' · needs ' + e(s['record needed'])) if s['record needed'] else ''}</li>" for s in steps[:6])
    rows_a = ''.join(f"<tr><td>{e(a['time'])}</td><td>{e(a['who'])}</td><td>{e(a['what'])}</td></tr>" for a in audit)
    ev = ''
    if case['domain'] == 'hospital' and case['central']['type'] == 'Patient':
        ev = ('<h2>Evidence report for doctors (records, time order)</h2><table><tr><th>When</th><th>Record</th><th>Fact</th></tr>' +
              ''.join(f"<tr><td>{r['when']}</td><td>{r['source']}</td><td>{e(r['fact'])}</td></tr>" for r in clinical_evidence(case, facts)) + '</table>')
    so = signoff or {}
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{cid} decision record</title><style>
body{{font-family:system-ui,Arial;max-width:1000px;margin:24px auto;padding:0 16px;color:#222;line-height:1.5}}
table{{border-collapse:collapse;width:100%;margin:8px 0 18px}}td,th{{border:1px solid #ccc;padding:6px;vertical-align:top;font-size:14px}}
th{{background:#f3f3f3;text-align:left}}.final{{background:#EEEDFE;padding:12px;border-radius:6px;font-weight:600}}.note{{color:#666;font-size:13px}}</style></head><body>
<h1>{cid}: {e(case['title'])}</h1>
<p>{e(case['type'])} · {e(case['central']['type'])}: {e(case['central']['name'])} · priority {e(case['priority'])} · prepared for: {e(role)} · {today}</p>
<p class='final'>{HUMAN_FINAL}</p>
{brief_html(b, assessments, claims, conflicts)}
<h2>Readiness to close: {ready[0]}%</h2><p class='note'>{e(', '.join(f'{k} {v}%' for k, v in ready[1].items()))}</p>
<h2>Key facts</h2><table><tr><th>ID</th><th>Key point</th><th>Source · reliability</th><th>Status</th></tr>{rows_k}</table>
<h2>Decision options</h2><table><tr><th>Chosen</th><th>Option</th><th>Evidence fit</th><th>Facts for</th><th>Facts against</th><th>Consequence</th></tr>{rows_o}</table>
<h2>Reviewer decision</h2><p>Reviewer: {e(so.get('reviewer', ''))}<br>Decision and reasons: {e(so.get('decision', 'not yet recorded'))}<br>
Confirmed as a human decision: {'yes' if so.get('confirmed') else 'no'}</p>
<h2>Laws and confidence</h2><table><tr><th>Law / policy</th><th>Confidence</th><th>Facts</th></tr>{rows_l}</table>
<h2>Next steps</h2><ul>{rows_s}</ul>{ev}
<h2>All usable facts ({len(final)} verified of {len(usable)})</h2><table><tr><th>ID</th><th>Status</th><th>Reliability</th><th>Fact (short)</th></tr>{rows_f}</table>
<h2>Audit trail</h2><table><tr><th>Time</th><th>Who</th><th>Change</th></tr>{rows_a}</table>
<p class='note'>Synthetic demo. Law rows are plain-English summaries with real law names and article numbers; check the official text.
The assessment weighs recorded evidence; it is not a finding of fact or law. Confidence scores are not probabilities of fault.</p></body></html>"""
