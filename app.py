"""EvidenceBound Facts-to-Law — court and hospital case workspace (Streamlit). Three tabs: Brief, Evidence, Decide.
Deploy on Streamlit Community Cloud from a PRIVATE GitHub repo. Secrets: GROQ_API_KEY, OWNER_CODE, DEMO_AI_RUNS."""
import os, io, copy, json, hashlib
import html as _h
from datetime import date, datetime
import pandas as pd
import streamlit as st
import ftl_core as core

st.set_page_config(page_title='Facts-to-Law workspace', page_icon='⚖️', layout='wide', initial_sidebar_state='expanded', menu_items={})
st.markdown("""<style>
#MainMenu, [data-testid="stMainMenu"], [data-testid="stDecoration"], .stDeployButton, [data-testid="stAppDeployButton"],
footer, [class*="viewerBadge"] {display:none !important;}
.final-banner {background:#EEEDFE;border:1px solid #AFA9EC;color:#26215C;padding:8px 14px;border-radius:10px;font-weight:600;margin:4px 0 10px}
.chip {display:inline-block;padding:2px 10px;border-radius:12px;font-size:13px;margin:0 6px 4px 0}
.pHigh {background:#FCEBEB;color:#791F1F} .pMedium {background:#FAEEDA;color:#633806} .pLow {background:#F1EFE8;color:#444441}
.kpi {border:1px solid #e5e5e5;border-radius:10px;padding:8px 14px;background:#fff} .kpi b {font-size:24px;display:block}
.brief p {margin:0 0 6px 0} .lbl {color:#5F5E5A;font-weight:600;display:inline-block;min-width:118px}
.vs {color:#888;font-style:italic;margin:0 6px}
</style>""", unsafe_allow_html=True)

HERE = os.path.dirname(__file__)
WORKBOOK = os.path.join(HERE, 'Facts_to_Law_Scenarios.xlsx')
MAX_CHARS, MAX_AUDIO_MB = 2000, 10

def secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)

KEY = secret('GROQ_API_KEY')
MODEL = secret('GROQ_MODEL', core.DEFAULT_MODEL)
MAX_AI_RUNS = int(secret('DEMO_AI_RUNS', 15))
OWNER_CODE = secret('OWNER_CODE')

ss = st.session_state
for k, v in (('ai_runs', 0), ('runs_done', set()), ('owner', False), ('fact_rev', {}), ('link_rev', {}), ('gap_rev', {}),
             ('extra', {}), ('signoff', {}), ('result', {}), ('assess_ai', {}), ('brief_ar', {}), ('claim_ai', {}),
             ('voice_draft', None), ('wb_bytes', None), ('audit', {}), ('chosen', {})):
    ss.setdefault(k, v)

def runs_left():
    return 10 ** 6 if ss.owner else MAX_AI_RUNS - ss.ai_runs

def spend_run():
    if not ss.owner:
        ss.ai_runs += 1

def log(cid, what, who=None):
    ss.audit.setdefault(cid, []).append({'time': datetime.now().strftime('%d %b %H:%M:%S'), 'who': who or ss.get('reviewer_name', 'Reviewer'), 'what': what})

def rtl(text):
    return f"<div dir='rtl' style='text-align:right;font-size:16px;line-height:1.9;padding:10px 14px;border:1px solid #ddd;border-radius:8px'>{_h.escape(text)}</div>"

def show_html(html, height):
    if hasattr(st, 'iframe'):
        st.iframe(html, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=height)

@st.cache_data(show_spinner=False)
def load_data(wb_bytes):
    return core.load_workbook_data(io.BytesIO(wb_bytes))

@st.cache_data(show_spinner=False, max_entries=300)
def cached_run(case_json, use_ai, wb_hash):
    case = json.loads(case_json)
    return core.run_case(case, DATA, case['case_id'], KEY if use_ai else None, MODEL)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader('Settings')
    use_ai = st.toggle('Use AI', value=bool(KEY) and runs_left() > 0, disabled=not KEY or runs_left() <= 0)
    if not KEY:
        st.caption('AI not configured: rule-based mode.')
    elif ss.owner:
        st.caption('Presenter mode: unlimited AI runs.')
    else:
        st.caption(f'AI runs left this session: {max(runs_left(), 0)} of {MAX_AI_RUNS}')
    if OWNER_CODE and not ss.owner:
        code = st.text_input('Presenter code', type='password', help='For the presenter only. Removes the run limit.')
        if code:
            if code == OWNER_CODE:
                ss.owner = True; st.rerun()
            st.caption('Code not recognised.')
    ss.reviewer_name = st.text_input('Reviewer name', ss.get('reviewer_name', 'Demo reviewer'))
    st.divider()
    st.markdown('**Scenario workbook**')
    up = st.file_uploader('Load your own scenarios (.xlsx)', type=['xlsx'], help='Same sheets and columns as the demo workbook.')
    if up is not None:
        ss.wb_bytes = up.getvalue()
    if ss.wb_bytes and st.button('Back to demo workbook'):
        ss.wb_bytes = None; st.rerun()
    with open(WORKBOOK, 'rb') as fh:
        demo_bytes = fh.read()
    st.download_button('Download the demo workbook', demo_bytes, file_name='Facts_to_Law_Scenarios.xlsx')
    st.divider()
    st.markdown('**How it works**\n1. Pick a case from today\'s list\n2. Read the **Brief**: what happened, what\'s disputed, '
                'what\'s missing, and an assessment of the evidence\n3. Check facts in **Evidence**\n4. Choose and sign in **Decide**\n\n'
                '**The human decision is final.**')

wb_bytes = ss.wb_bytes or demo_bytes
WB_HASH = hashlib.md5(wb_bytes).hexdigest()[:10]
try:
    DATA = load_data(wb_bytes)
except Exception as e:
    st.error(f'Could not read the workbook: {type(e).__name__}. Check it has the same sheets and columns as the demo workbook.')
    st.stop()

def case_with_extra(cid):
    case = copy.deepcopy(DATA['cases'][cid])
    for sid, v in ss.extra.get(cid, {}).items():
        case['sources'][sid] = copy.deepcopy(v)
        if sid not in case['reliability']:
            case['reliability'][sid] = 'party record' if v[1] == 'documented' else 'interested party'
    return case

def reviewed(cid, res):
    facts, links = core.apply_review(res, ss.fact_rev.get(cid, {}), ss.link_rev.get(cid, {}))
    claims = core.all_claims(DATA, cid, facts, ss.gap_rev.get(cid, {}))
    return facts, links, claims

def due_label(n):
    return 'Overdue' if n < 0 else 'Due today' if n == 0 else 'Tomorrow' if n == 1 else f'In {n} days'

# ---------------------------------------------------------------- demo seed: one case half reviewed, so progress is visible
if not ss.get('seeded') and 'LAB-2026-305' in DATA['cases']:
    cid0 = 'LAB-2026-305'
    r0 = cached_run(json.dumps(case_with_extra(cid0), sort_keys=True), False, WB_HASH)
    rev = {}
    for f in r0['facts']:
        if f['allowed'] and f['source_id'] in ('S3', 'S4'):
            rev[f['key']] = {'status': 'verified', 'text': '', 'note': 'checked against the original document'}
        elif f['allowed'] and 'paid in cash' in f['quote'].lower():
            rev[f['key']] = {'status': 'disputed', 'text': '', 'note': 'no receipt produced'}
    ss.fact_rev[cid0] = rev
    ss.link_rev[cid0] = {(l['fact_key'], l['law_id']): 'accept' for l in r0['links'] if l['fact_key'] in rev and rev[l['fact_key']]['status'] == 'verified'}
    ss.audit[cid0] = [{'time': 'earlier today', 'who': 'Case officer (demo)', 'what': 'Verified contract and bank statement facts; marked the cash-payment claim as disputed; accepted their law links.'}]
    ss.seeded = True

# ---------------------------------------------------------------- header + worklist
st.title('⚖️ EvidenceBound Facts-to-Law')
st.markdown(f"<div class='final-banner'>👤 {core.HUMAN_FINAL}</div>", unsafe_allow_html=True)

rows = []
for cid, c in DATA['cases'].items():
    if c['status'] != 'Open':
        continue
    stored = ss.result.get(cid)
    res = stored[1] if stored else cached_run(json.dumps(case_with_extra(cid), sort_keys=True), False, WB_HASH)
    facts, links, claims = reviewed(cid, res)
    rows.append({'priority': c['priority'], 'case': cid, 'area': c['domain'].capitalize(), 'type': c['type'],
                 'central': f"{c['central']['type']}: {c['central']['name']}", 'summary': c['headline'],
                 'due': due_label(c['due_in_days']), 'ready %': core.readiness(facts, links, claims)[0],
                 '_p': {'High': 0, 'Medium': 1, 'Low': 2}.get(c['priority'], 3), '_d': c['due_in_days']})
wl = pd.DataFrame(rows).sort_values(['_p', '_d', 'case']) if rows else pd.DataFrame()
with st.expander(f"📋 Today's worklist — {len(wl)} open · {int((wl['priority'] == 'High').sum()) if len(wl) else 0} high priority · "
                 f"{int((wl['_d'] == 0).sum()) if len(wl) else 0} due today", expanded=True):
    area = st.radio('Show', ['All', 'Court', 'Hospital'], horizontal=True, key='area', label_visibility='collapsed')
    if area != 'All' and len(wl):
        wl = wl[wl['area'] == area]
    if not len(wl):
        st.info('No open cases.'); st.stop()
    show = wl.drop(columns=['_p', '_d']).copy()
    show['priority'] = show['priority'].map({'High': '🔴 High', 'Medium': '🟠 Medium', 'Low': '⚪ Low'}).fillna(show['priority'])
    sel = st.dataframe(show, hide_index=True, width='stretch', on_select='rerun', selection_mode='single-row', key='wl',
                       column_config={'ready %': st.column_config.ProgressColumn('ready', min_value=0, max_value=100, format='%d%%'),
                                      'summary': st.column_config.TextColumn('summary', width='large')})
picked = None
try:
    if sel and sel.selection.rows:
        picked = show.iloc[sel.selection.rows[0]]['case']
except Exception:
    picked = None
ids = list(show['case'])
default = ids.index(picked) if picked in ids else ids.index(ss.get('open_case')) if ss.get('open_case') in ids else 0
cid = st.selectbox('Open case', ids, index=default, format_func=lambda x: f"{x} — {DATA['cases'][x]['title']}", key='case_box')
ss.open_case = cid
case = case_with_extra(cid)
case_json = json.dumps(case, sort_keys=True)
c = DATA['cases'][cid]

# ---------------------------------------------------------------- case header
st.markdown(f"## {cid} · {c['title']}")
st.markdown(f"<span class='chip p{c['priority']}'>{c['priority']} priority</span><span class='chip pLow'>{c['domain'].capitalize()} · {c['type']}</span>"
            f"<span class='chip pLow'>{due_label(c['due_in_days'])}</span>"
            f"<span class='chip pLow'>Central: {c['central']['type']} — {_h.escape(c['central']['name'])}</span>"
            + ''.join(f"<span class='chip pLow'>⚖️ {_h.escape(core.law_label(DATA, l))}</span>" for l in c['laws']), unsafe_allow_html=True)
roles = list(core.ROLES_BY_DOMAIN.get(c['domain'], {'Reviewer': []}))
hc1, hc2, hc3 = st.columns([3, 1.3, 2])
role = hc1.radio('I am the…', roles, horizontal=True, key=f'role-{c["domain"]}')
stored = ss.result.get(cid)
if not stored or stored[0] != case_json:
    ss.result[cid] = (case_json, cached_run(case_json, False, WB_HASH))
res = ss.result[cid][1]
if hc2.button('🤖 Record facts with AI', disabled=not (KEY and use_ai and runs_left() > 0), help='Uses one AI run.'):
    run_id = hashlib.md5((case_json + 'ai').encode()).hexdigest()
    if run_id not in ss.runs_done:
        spend_run(); ss.runs_done.add(run_id)
    with st.spinner('Recording facts...'):
        ss.result[cid] = (case_json, cached_run(case_json, True, WB_HASH))
    res = ss.result[cid][1]
    log(cid, f"Facts recorded with AI ({res['modes']['facts']}).")
hc3.caption(f"Facts: {res['modes']['facts']} · law links: {res['modes']['links']}" + (f" · {res['dropped']} AI link(s) removed by checks" if res.get('dropped') else ''))

facts, links, claims = reviewed(cid, res)
conflicts = core.conflicts_view(DATA, cid, case, facts)
steps = core.next_steps(DATA, cid, facts, claims)
laws = core.law_scores(DATA, cid, facts, links)
ready, ready_parts = core.readiness(facts, links, claims)
assessments = {cv['claim_no']: core.assess(cv, facts) for cv in claims}
ai_a = ss.assess_ai.get(cid)
if ai_a and ai_a[0] == case_json:
    for k, v in ai_a[1].items():
        if k in assessments:
            assessments[k] = v
b = core.brief(case, facts, claims, conflicts, steps, role)
options = core.options_view(DATA, cid, facts)

t_brief, t_evid, t_dec = st.tabs(['📝 Brief', '🔎 Evidence', '✅ Decide'])

# ================================================================ BRIEF
with t_brief:
    lang = st.radio('Language', ['English', 'العربية'], horizontal=True, key='lang', label_visibility='collapsed')
    usable_n, rec_n = b['counts']
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f"<div class='kpi'><b>{ready}%</b>ready to close</div>", unsafe_allow_html=True)
    m2.markdown(f"<div class='kpi'><b>{usable_n}</b>usable facts ({rec_n} from records)</div>", unsafe_allow_html=True)
    m3.markdown(f"<div class='kpi'><b>{len(conflicts)}</b>key conflicts</div>", unsafe_allow_html=True)
    m4.markdown(f"<div class='kpi'><b>{len(b['missing'])}</b>records still needed</div>", unsafe_allow_html=True)

    brief_lines = [('What happened', b['happened']), ('Disputed', '; '.join(b['disputed']) or 'Nothing major.'),
                   ('Missing', '; '.join(b['missing']) or 'No open records.'), ('At stake', b['stake'] or '—'), ('Deadline', b['deadline'] or '—')]
    with st.container(border=True):
        st.markdown('<div class="brief">' + ''.join(f"<p><span class='lbl'>{k}</span>{_h.escape(v)}</p>" for k, v in brief_lines) + '</div>',
                    unsafe_allow_html=True)
        e1, e2, e3 = c.get('eosb', ('', '', ''))
        if e1 and e2 and e3:
            est = core.eosb_estimate(e1, e2, e3)
            if est:
                st.markdown(f"<p><span class='lbl'>End-of-service</span>≈ <b>AED {est['amount']:,}</b> for {est['years']} years on basic "
                            f"AED {float(e1):,.0f} <small>(estimate, Art. 51)</small></p>", unsafe_allow_html=True)
                with st.expander('Adjust the end-of-service estimate'):
                    q1, q2, q3 = st.columns(3)
                    bb = q1.number_input('Basic monthly wage (AED)', value=float(e1), step=500.0)
                    s0 = q2.date_input('Start', pd.Timestamp(e2).date()); s1 = q3.date_input('End', pd.Timestamp(e3).date())
                    est2 = core.eosb_estimate(bb, s0, s1)
                    if est2:
                        st.write(f"**AED {est2['amount']:,}** · {est2['years']} years · daily basic AED {est2.get('daily', 0):,} · "
                                 f"first 5 years AED {est2.get('first', 0):,} · after 5 years AED {est2.get('later', 0):,}")
                        st.caption(est2['note'])

    st.markdown('#### Assessment of the evidence')
    st.caption('An evidence-based view on each claim, weighing official and independent records above interested parties. '
               'It is not a decision — the human decision is final.')
    for cv in claims:
        a = assessments[cv['claim_no']]
        with st.container(border=True):
            st.markdown(f"{a['icon']} **{cv['claim']}** — **{a['verdict']}** · {a['confidence']} confidence"
                        + (' · _AI, checked_' if a.get('by') == 'AI' else ''))
            st.markdown(f"<small>{_h.escape(a['text'])}</small>", unsafe_allow_html=True)
    if st.button('Refine the assessment with AI', disabled=not (KEY and use_ai and runs_left() > 0), help='Uses one AI run; checked for citations and banned wording.'):
        spend_run()
        with st.spinner('Weighing the evidence...'):
            got, note = core.ai_assess(claims, facts, KEY, MODEL)
        if got:
            ss.assess_ai[cid] = (case_json, got); log(cid, 'Assessment refined with AI (checked).'); st.rerun()
        st.error(f'The AI could not answer ({note}). The rule-based assessment stays.')

    if conflicts:
        st.markdown('#### Key conflicts')
        for cf in conflicts:
            stronger = {'A': 'left side', 'B': 'right side', '=': 'neither side clearly'}[cf['stronger']]
            with st.container(border=True):
                st.markdown(f"**{cf['point']}** <small>· stronger evidence: {stronger}</small>", unsafe_allow_html=True)
                x1, x2 = st.columns(2)
                x1.markdown(f"<small>{_h.escape(cf['side_a'])}<br><i>{_h.escape(cf['a_rel'])}</i></small>", unsafe_allow_html=True)
                x2.markdown(f"<small>{_h.escape(cf['side_b'])}<br><i>{_h.escape(cf['b_rel'])}</i></small>", unsafe_allow_html=True)

    st.markdown(f'#### Your next move · {role}')
    for s in b['next']:
        st.markdown(f"- **{s['step']}**" + (f" — needs _{s['record needed']}_" if s['record needed'] else '') + f" <small>({s['owner']})</small>",
                    unsafe_allow_html=True)

    if lang == 'العربية':
        text_en = '\n'.join(f'{k}: {v}' for k, v in brief_lines) + '\n' + '\n'.join(
            f"{cv['claim']} — {assessments[cv['claim_no']]['verdict']} ({assessments[cv['claim_no']]['confidence']}). {assessments[cv['claim_no']]['text']}"
            for cv in claims)
        akey = hashlib.md5((cid + role + text_en).encode()).hexdigest()
        if akey in ss.brief_ar:
            st.markdown('#### الملخص بالعربية'); st.markdown(rtl(ss.brief_ar[akey]), unsafe_allow_html=True)
            st.caption('Machine translation — check before use. The English brief is the working version.')
        elif st.button('Translate the brief into Arabic (AI)', disabled=not (KEY and runs_left() > 0)):
            spend_run()
            with st.spinner('Translating...'):
                tr, note = core.translate(KEY, MODEL, text_en, 'en', 'ar')
            if tr:
                ss.brief_ar[akey] = tr; st.rerun()
            st.error(f'Translation failed ({note}).')
        elif not KEY:
            st.info('Arabic needs the AI to be configured.')

# ================================================================ EVIDENCE
with t_evid:
    st.markdown('#### Key facts')
    kf = core.key_facts(facts, claims, conflicts, case)
    st.dataframe(pd.DataFrame(kf), hide_index=True, width='stretch',
                 column_config={'key point': st.column_config.TextColumn('key point', width='medium'),
                                'quote': st.column_config.TextColumn('exact quote', width='large')})

    with st.expander(f"Check and edit all facts ({sum(f['allowed'] for f in facts)} allowed · {sum(not f['allowed'] for f in facts)} not allowed)"):
        st.caption('Set each fact to verified, disputed or rejected, or correct the wording. Everything updates straight away. '
                   'Not-allowed facts stay out of the record.')
        df = pd.DataFrame([{'id': f['fact_id'], 'fact (short)': core.short_text(f, case), 'reliability': f['reliability'],
                            'allowed': '✅' if f['allowed'] else '⛔ ' + f['excluded_reason'], 'status': f['status'] if f['allowed'] else 'rejected',
                            'edit wording': f['text'], 'note': f['note'], '_key': f['key']} for f in facts])
        edited = st.data_editor(df.drop(columns=['_key']), hide_index=True, width='stretch', key=f'fe-{cid}-{WB_HASH}',
                                disabled=['id', 'fact (short)', 'reliability', 'allowed'],
                                column_config={'status': st.column_config.SelectboxColumn('status', options=core.STATUSES),
                                               'fact (short)': st.column_config.TextColumn(width='large'),
                                               'edit wording': st.column_config.TextColumn(width='small')})
        rev = ss.fact_rev.setdefault(cid, {})
        changed = []
        for (_, row), key, f in zip(edited.iterrows(), df['_key'], facts):
            if not f['allowed']:
                continue
            cur = rev.get(key, {})
            new = {'status': row['status'], 'text': row['edit wording'] if (row['edit wording'] != f['text'] or cur.get('text')) else '',
                   'note': row['note'] or ''}
            if row['edit wording'] != f['text'] and core.has_words(row['edit wording'], core.JUDGEMENT):
                st.warning(f"{row['id']}: the new wording contains a judgement word, so it was not saved.")
                new['text'] = cur.get('text', '')
            if new != {**{'status': 'pending', 'text': '', 'note': ''}, **cur}:
                rev[key] = new
                changed.append(f"{row['id']} → {new['status']}" + (' (wording edited)' if new['text'] and new['text'] != cur.get('text') else ''))
        if changed:
            log(cid, 'Fact check: ' + '; '.join(changed)); st.rerun()

    st.markdown('#### Evidence map')
    opts = [cv['claim'] for cv in claims] + ['✏️ Write my own claim (AI)']
    pick = st.radio('Claim', opts, key=f'claim-{cid}', label_visibility='collapsed')
    cv = None
    if pick.startswith('✏️'):
        own = st.text_input('Your claim (a neutral statement about what happened)', key=f'own-{cid}')
        ck = f'{cid}|{case_json}|{own}'
        if st.button('Weigh with AI', disabled=not (own and KEY and use_ai and runs_left() > 0)):
            spend_run()
            with st.spinner('Weighing...'):
                got, note = core.ai_claim(own, facts, KEY, MODEL)
            if got:
                ss.claim_ai[ck] = got
            else:
                st.error(f'The AI could not answer ({note}).')
        cv = ss.claim_ai.get(ck)
    else:
        cv = claims[opts.index(pick)]
    if cv:
        a = core.assess(cv, facts)
        st.markdown(f"{a['icon']} **{a['verdict']}** · {a['confidence']} confidence — <small>{_h.escape(a['text'])}</small>", unsafe_allow_html=True)
        N, E = core.argument_graph(cv, facts)
        show_html(core.argument_html(N, E, 520), 560)

    st.markdown('#### Records still needed')
    gt = core.gaps_table(claims)
    if gt:
        gdf = pd.DataFrame(gt)
        ged = st.data_editor(gdf[['record needed', 'gap', 'facts', 'received']], hide_index=True, width='stretch', key=f'gaps-{cid}-{WB_HASH}',
                             disabled=['record needed', 'gap', 'facts'], column_config={'received': st.column_config.CheckboxColumn('received?')})
        grev = ss.gap_rev.setdefault(cid, {})
        diff = [(k, bool(r), n) for r, k, n in zip(ged['received'], gdf['gap_key'], gdf['record needed']) if bool(r) != bool(grev.get(k))]
        if diff:
            for k, r, n in diff:
                grev[k] = r
            log(cid, 'Records: ' + '; '.join(f"{n} {'received' if r else 'reopened'}" for _, r, n in diff)); st.rerun()

    if st.toggle(f"🕸️ Show knowledge graph (centred on the {c['central']['type'].lower()})", key=f'kg-{cid}'):
        N, E = core.entity_graph(cid, case, DATA, facts, links, claims)
        show_html(core.graph_html(N, E, 620), 680)

    with st.expander(f"📄 Case documents ({len(case['sources'])}) and add new proof"):
        cols = st.columns(2)
        for i, (sid, v) in enumerate(case['sources'].items()):
            meta = v[4] if len(v) > 4 else None
            with cols[i % 2]:
                lab = f"{sid} · {v[0]} ({v[1]}, {case['reliability'].get(sid, '')})" + (f" · from {v[3]}" if v[3] else '') + (' · 🎙️ added' if meta else '')
                new_text = st.text_area(lab, v[2], height=110, max_chars=MAX_CHARS, key=f'src-{cid}-{sid}')
                if new_text != v[2]:
                    ss.extra.setdefault(cid, {})[sid] = [v[0], v[1], new_text] + list(v[3:])
                    log(cid, f'Source {sid} text edited.'); st.rerun()
                if meta and meta.get('original'):
                    st.markdown(rtl(meta['original'] if meta['lang'] == 'ar' else meta.get('translation', '')), unsafe_allow_html=True)
                if sid in ss.extra.get(cid, {}) and sid not in DATA['cases'][cid]['sources'] and st.button(f'Remove {sid}', key=f'rm-{cid}-{sid}'):
                    ss.extra[cid].pop(sid, None); log(cid, f'Proof {sid} removed.'); st.rerun()
        st.markdown('**➕ Add new proof**')
        gaps_open = [g for g in core.gaps_table(claims) if not g['received']]
        gap_opts = ['(none)'] + [f"{g['record needed']} — {g['gap']}" for g in gaps_open]
        proles = list(case['parties']) + ['Record (no person)']

        def add_source(label, kind, text, party, closes, meta=None):
            n = len(case['sources']) + 1
            while f'S{n}' in case['sources']:
                n += 1
            row = [label, kind, text.strip()[:MAX_CHARS], party if party != 'Record (no person)' else '']
            if meta:
                row.append(meta)
            ss.extra.setdefault(cid, {})[f'S{n}'] = row
            msg = f"Proof S{n} added: {label}"
            if closes and closes != '(none)':
                g = gaps_open[gap_opts.index(closes) - 1]
                ss.gap_rev.setdefault(cid, {})[g['gap_key']] = True
                msg += f" — closes gap: {g['record needed']}"
            log(cid, msg); ss.voice_draft = None; st.rerun()

        tv, tt = st.tabs(['🎙️ Live recording (Arabic or English)', '⌨️ Typed record'])
        with tv:
            if not KEY:
                st.info('Live recording needs the AI to be configured.')
            else:
                v1, v2, v3 = st.columns(3)
                lang_v = v1.radio('Spoken language', ['ar', 'en'], format_func=lambda x: core.LANGS[x], horizontal=True, key='v-lang')
                who = v2.selectbox('Who is speaking', proles, key='v-who')
                vlabel = v3.text_input('Proof name', f'{who} recorded statement', key='v-label')
                r1, r2 = st.columns(2)
                audio = r1.audio_input('Record now', key=f'v-rec-{cid}')
                upload = r2.file_uploader('…or upload a recording', type=['wav', 'mp3', 'm4a', 'ogg', 'webm', 'mp4'], key=f'v-up-{cid}')
                clip = upload or audio
                if st.button('Transcribe and translate', disabled=clip is None or runs_left() <= 0):
                    data = clip.getvalue()
                    if len(data) > MAX_AUDIO_MB * 1024 * 1024:
                        st.error(f'Recording is larger than {MAX_AUDIO_MB} MB.')
                    else:
                        spend_run()
                        with st.spinner('Transcribing...'):
                            text, note = core.groq_transcribe(KEY, data, getattr(clip, 'name', 'speech.wav'), lang_v)
                        if not text:
                            st.error(f'Could not transcribe: {note}.')
                        else:
                            other = 'en' if lang_v == 'ar' else 'ar'
                            with st.spinner('Translating...'):
                                tr, note2 = core.translate(KEY, MODEL, text, lang_v, other)
                            ss.voice_draft = {'cid': cid, 'lang': lang_v, 'original': text, 'translation': tr or '', 'who': who, 'label': vlabel}
                d = ss.voice_draft
                if d and d['cid'] == cid:
                    other = 'en' if d['lang'] == 'ar' else 'ar'
                    o, t = st.columns(2)
                    d['original'] = o.text_area(f"Transcript ({core.LANGS[d['lang']]})", d['original'], height=120, key='v-orig')
                    d['translation'] = t.text_area(f"Translation ({core.LANGS[other]})", d['translation'], height=120, key='v-tr')
                    for col, txt, lg in ((o, d['original'], d['lang']), (t, d['translation'], other)):
                        if lg == 'ar' and txt:
                            col.markdown(rtl(txt), unsafe_allow_html=True)
                    closes = st.selectbox('Does this proof close a gap?', gap_opts, key='v-closes')
                    ok = st.checkbox('I have checked the transcript and the translation against the recording.', key='v-ok')
                    if st.button('Add as proof', type='primary', disabled=not ok):
                        english = d['original'] if d['lang'] == 'en' else d['translation']
                        if english.strip():
                            add_source(d['label'], 'stated', english, d['who'], closes,
                                       {'lang': d['lang'], 'original': d['original'].strip(), 'translation': d['translation'].strip()})
                        st.error('An English version is needed to record facts.')
        with tt:
            t1, t2, t3 = st.columns(3)
            tlabel = t1.text_input('Proof name', 'New record', key='t-label')
            tkind = t2.radio('Kind', ['documented', 'stated'], horizontal=True, key='t-kind')
            twho = t3.selectbox('From', proles, key='t-who')
            ttext = st.text_area('Text (one fact per sentence)', key='t-text', height=90,
                                 placeholder='e.g. Junction camera footage shows the light facing car A was red at 11:20:01.')
            tcloses = st.selectbox('Does this proof close a gap?', gap_opts, key='t-closes')
            if st.button('Add record', disabled=not ttext.strip()):
                add_source(tlabel, tkind, ttext, twho, tcloses)

    with st.expander('Timeline and set-aside items'):
        tl = core.timeline(case, facts)
        st.dataframe(pd.DataFrame([{'when': r['when'], 'id': r['fact_id'], 'fact': core.short_text(next(f for f in facts if f['fact_id'] == r['fact_id']), case),
                                    'status': r['status']} for r in tl]) if tl else pd.DataFrame(), hide_index=True, width='stretch')
        setaside = [{'item': r.get('quote') or r.get('text'), 'why set aside': r['reason'], 'law': ''} for r in res['removed']] + \
                   [{'item': f['quote'], 'why set aside': f['excluded_reason'], 'law': core.law_label(DATA, f['excluded_law'])} for f in facts if not f['allowed']]
        if setaside:
            st.dataframe(pd.DataFrame(setaside), hide_index=True, width='stretch')

# ================================================================ DECIDE
with t_dec:
    st.markdown(f"<div class='final-banner'>👤 {core.HUMAN_FINAL}</div>", unsafe_allow_html=True)
    st.markdown('#### Laws and confidence')
    st.caption('Confidence = how well recorded evidence supports the fact-to-law link (match 30%, source reliability 20%, fact verified 30%, '
               'reviewer accepted 20%; capped at 95%). It is not a probability of fault.')
    st.dataframe(pd.DataFrame([{'law / policy': r['law'], 'chosen': '★' if r['primary'] else '', 'confidence': r['confidence'], 'band': r['band'],
                                'facts': r['facts']} for r in laws]), hide_index=True, width='stretch',
                 column_config={'confidence': st.column_config.ProgressColumn('confidence', min_value=0, max_value=100, format='%d%%')})
    with st.expander(f"Review law links ({sum(l['decision'] != 'pending' for l in links)} of {len(links)} reviewed) and law texts"):
        by_key = {f['key']: f for f in facts}
        if links:
            ldf = pd.DataFrame([{'fact': f"{l['fact_id']} {core.short_text(by_key[l['fact_key']], case, 12)}", 'law': l['law_id'], 'why': l['why'],
                                 'confidence': core.link_confidence(l, by_key[l['fact_key']])[0], 'decision': l['decision'],
                                 '_k': (l['fact_key'], l['law_id'])} for l in links])
            led = st.data_editor(ldf.drop(columns=['_k']), hide_index=True, width='stretch', key=f'links-{cid}-{WB_HASH}',
                                 disabled=['fact', 'law', 'why', 'confidence'],
                                 column_config={'decision': st.column_config.SelectboxColumn('decision', options=['pending', 'accept', 'reject']),
                                                'confidence': st.column_config.ProgressColumn('confidence', min_value=0, max_value=100, format='%d%%')})
            lrev = ss.link_rev.setdefault(cid, {})
            diff = [(k, dcs, row['fact'][:4]) for dcs, k, (_, row) in zip(led['decision'], ldf['_k'], ldf.iterrows()) if dcs != lrev.get(k, 'pending')]
            if diff:
                for k, dcs, _ in diff:
                    lrev[k] = dcs
                log(cid, 'Law links: ' + '; '.join(f"{fid.strip()}→{k[1]} {dcs}" for k, dcs, fid in diff)); st.rerun()
        for lid in core.case_law_ids(DATA, cid):
            r = core.law_row(DATA, lid)
            st.markdown(f"**{core.law_label(DATA, lid)}** — {r['summary']} _({r['text_type']})_" + (f" [source]({r['source_url']})" if r['source_url'] else ''))

    st.markdown('#### Decision options')
    st.caption('Each option shows the facts that support or weigh against it. The tool does not pick one — you do.')
    if options:
        st.dataframe(pd.DataFrame(options).drop(columns=['no']), hide_index=True, width='stretch',
                     column_config={'option': st.column_config.TextColumn(width='large'), 'consequence': st.column_config.TextColumn(width='medium')})
    so = ss.signoff.setdefault(cid, {})
    prev_choice = ss.chosen.get(cid, [])
    chosen = st.multiselect('Options I choose', [o['option'] for o in options], default=prev_choice, key=f'opt-{cid}')
    if chosen != prev_choice:
        ss.chosen[cid] = chosen; log(cid, 'Options chosen: ' + ('; '.join(chosen) or 'none'))
    dec = st.text_area('My decision and reasons (my words, not the tool\'s)', so.get('decision', ''), key=f'dec-{cid}', height=90)
    conf_ok = st.checkbox('I confirm this is my decision as the responsible person. The tool did not decide it.', so.get('confirmed', False), key=f'conf-{cid}')
    if dec != so.get('decision', '') or conf_ok != so.get('confirmed', False):
        if conf_ok and not so.get('confirmed'):
            log(cid, 'Decision confirmed by reviewer.')
        so.update({'reviewer': ss.reviewer_name, 'decision': dec, 'confirmed': conf_ok})

    with st.expander('How it connects (fact → law paths)'):
        for cn in core.connections(cid, case, facts, links, DATA, limit=6):
            st.markdown(f"- {cn['path']} — **{cn['confidence']}%** ({cn['band']}, {cn['decision']})")
    if c['domain'] == 'hospital' and c['central']['type'] == 'Patient':
        with st.expander('Evidence report for doctors (records only, time order)'):
            ev = core.clinical_evidence(case, facts)
            st.dataframe(pd.DataFrame(ev)[['when', 'fact', 'source', 'status']] if ev else pd.DataFrame(), hide_index=True, width='stretch')
    with st.expander(f"Audit trail ({len(ss.audit.get(cid, []))} entries)"):
        st.dataframe(pd.DataFrame(ss.audit.get(cid, [])), hide_index=True, width='stretch')

    st.download_button('⬇️ Download decision record (HTML)',
                       core.report_v3(cid, case, DATA, facts, links, claims, laws, core.order_steps(steps, c['domain'], role)[0], (ready, ready_parts),
                                      b, assessments, conflicts, options, ss.chosen.get(cid, []), so, ss.audit.get(cid, []), date.today().isoformat(), role),
                       file_name=f'decision_record_{cid}.html', mime='text/html')
