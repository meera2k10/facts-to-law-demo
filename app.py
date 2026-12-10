"""EvidenceBound Facts-to-Law — court and hospital case workspace (Streamlit).
Deploy on Streamlit Community Cloud from a PRIVATE GitHub repo. Secrets: GROQ_API_KEY, OWNER_CODE, DEMO_AI_RUNS."""
import os, io, copy, json, hashlib
import html as _h
from datetime import date
import pandas as pd
import streamlit as st
import ftl_core as core

st.set_page_config(page_title='Facts-to-Law workspace', page_icon='⚖️', layout='wide', initial_sidebar_state='expanded', menu_items={})
st.markdown("""<style>
#MainMenu, [data-testid="stMainMenu"], [data-testid="stDecoration"], .stDeployButton, [data-testid="stAppDeployButton"],
footer, [class*="viewerBadge"] {display:none !important;}
.final-banner {background:#EEEDFE;border:1px solid #AFA9EC;color:#26215C;padding:10px 14px;border-radius:10px;font-weight:600;margin:6px 0 10px}
.chip {display:inline-block;padding:2px 10px;border-radius:12px;font-size:13px;margin-right:6px}
.pHigh {background:#FCEBEB;color:#791F1F} .pMedium {background:#FAEEDA;color:#633806} .pLow {background:#F1EFE8;color:#444441}
.kpi {border:1px solid #e5e5e5;border-radius:10px;padding:10px 14px;background:#fff}
.kpi b {font-size:26px;display:block}
</style>""", unsafe_allow_html=True)

HERE = os.path.dirname(__file__)
WORKBOOK = os.path.join(HERE, 'Facts_to_Law_Scenarios.xlsx')
MAX_CHARS = 2000
MAX_AUDIO_MB = 10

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
             ('extra', {}), ('signoff', {}), ('result', {}), ('story', {}), ('claim_ai', {}), ('voice_draft', None), ('wb_bytes', None)):
    ss.setdefault(k, v)

def runs_left():
    return 10 ** 6 if ss.owner else MAX_AI_RUNS - ss.ai_runs

def spend_run():
    if not ss.owner:
        ss.ai_runs += 1

def rtl(text):
    return f"<div dir='rtl' style='text-align:right;font-size:16px;line-height:1.8;padding:8px 12px;border:1px solid #ddd;border-radius:8px'>{_h.escape(text)}</div>"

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
    reviewer = st.text_input('Reviewer name', 'Demo reviewer')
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
    st.markdown('**How it works**\n1. Pick a case from today\'s list\n2. Facts recorded with exact quotes\n3. Opinions and not-allowed data set aside\n'
                '4. You check each fact\n5. Claims compared; gaps name the record needed\n6. Laws linked with confidence\n7. **You decide** — human decision is final')

wb_bytes = ss.wb_bytes or demo_bytes
WB_HASH = hashlib.md5(wb_bytes).hexdigest()[:10]
try:
    DATA = load_data(wb_bytes)
except Exception as e:
    st.error(f'Could not read the workbook: {type(e).__name__}. Check it has the same sheets and columns as the demo workbook.')
    st.stop()

# ---------------------------------------------------------------- header
st.title('⚖️ EvidenceBound Facts-to-Law')
st.markdown(f"<div class='final-banner'>👤 {core.HUMAN_FINAL}</div>", unsafe_allow_html=True)
st.caption('Demo only: cases are synthetic. Law rows give real UAE law names and article numbers with plain-English summaries — '
           'check the official text. Do not enter real personal, court or patient data.')

def case_with_extra(cid):
    case = copy.deepcopy(DATA['cases'][cid])
    case['sources'].update(copy.deepcopy(ss.extra.get(cid, {})))
    return case

def reviewed(cid, res):
    facts, links = core.apply_review(res, ss.fact_rev.get(cid, {}), ss.link_rev.get(cid, {}))
    claims = core.all_claims(DATA, cid, facts, ss.gap_rev.get(cid, {}))
    return facts, links, claims

def due_label(n):
    return 'Overdue' if n < 0 else 'Due today' if n == 0 else 'Tomorrow' if n == 1 else f'In {n} days'

# ---------------------------------------------------------------- worklist
st.subheader("📋 Today's worklist")
rows = []
for cid, c in DATA['cases'].items():
    if c['status'] != 'Open':
        continue
    res = ss.result.get(cid, (None, None))[1] or cached_run(json.dumps(case_with_extra(cid), sort_keys=True), False, WB_HASH)
    facts, links, claims = reviewed(cid, res)
    rows.append({'priority': c['priority'], 'case': cid, 'area': c['domain'].capitalize(), 'type': c['type'],
                 'central': f"{c['central']['type']}: {c['central']['name']}", 'headline': c['headline'],
                 'due': due_label(c['due_in_days']), 'ready %': core.readiness(facts, links, claims)[0],
                 '_p': {'High': 0, 'Medium': 1, 'Low': 2}.get(c['priority'], 3), '_d': c['due_in_days']})
wl = pd.DataFrame(rows).sort_values(['_p', '_d', 'case']) if rows else pd.DataFrame()
area = st.radio('Show', ['All', 'Court', 'Hospital'], horizontal=True, key='area')
if area != 'All' and len(wl):
    wl = wl[wl['area'] == area]
k1, k2, k3, k4 = st.columns(4)
k1.markdown(f"<div class='kpi'><b>{len(wl)}</b>open cases</div>", unsafe_allow_html=True)
k2.markdown(f"<div class='kpi'><b>{int((wl['priority'] == 'High').sum()) if len(wl) else 0}</b>high priority</div>", unsafe_allow_html=True)
k3.markdown(f"<div class='kpi'><b>{int((wl['_d'] == 0).sum()) if len(wl) else 0}</b>due today</div>", unsafe_allow_html=True)
k4.markdown(f"<div class='kpi'><b>{int((wl['_d'] < 0).sum()) if len(wl) else 0}</b>overdue</div>", unsafe_allow_html=True)
if not len(wl):
    st.info('No open cases.'); st.stop()
show = wl.drop(columns=['_p', '_d']).copy()
show['priority'] = show['priority'].map({'High': '🔴 High', 'Medium': '🟠 Medium', 'Low': '⚪ Low'}).fillna(show['priority'])
sel = st.dataframe(show, hide_index=True, width='stretch', on_select='rerun', selection_mode='single-row', key='wl',
                   column_config={'ready %': st.column_config.ProgressColumn('ready to close', min_value=0, max_value=100, format='%d%%'),
                                  'headline': st.column_config.TextColumn('short summary', width='large')})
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

# ---------------------------------------------------------------- case header
st.divider()
c = DATA['cases'][cid]
st.markdown(f"## {cid} · {c['title']}")
st.markdown(f"<span class='chip p{c['priority']}'>{c['priority']} priority</span>"
            f"<span class='chip pLow'>{c['domain'].capitalize()} · {c['type']}</span>"
            f"<span class='chip pLow'>{due_label(c['due_in_days'])}</span>"
            f"<span class='chip pLow'>Central: {c['central']['type']} — {_h.escape(c['central']['name'])}</span>", unsafe_allow_html=True)
st.markdown('**Laws chosen for this case:** ' + ' · '.join(f"`{l}` {core.law_label(DATA, l)}" for l in c['laws']))

# result for this case: template by default, AI on request
stored = ss.result.get(cid)
if not stored or stored[0] != case_json:
    ss.result[cid] = (case_json, cached_run(case_json, False, WB_HASH))
res = ss.result[cid][1]
bcol1, bcol2 = st.columns([1, 3])
if bcol1.button('🤖 Record facts with AI', disabled=not (KEY and use_ai and runs_left() > 0), help='Uses one AI run.'):
    run_id = hashlib.md5((case_json + 'ai').encode()).hexdigest()
    if run_id not in ss.runs_done:
        spend_run(); ss.runs_done.add(run_id)
    with st.spinner('Recording facts...'):
        ss.result[cid] = (case_json, cached_run(case_json, True, WB_HASH))
    res = ss.result[cid][1]
bcol2.caption(f"Facts: {res['modes']['facts']} · Law links: {res['modes']['links']}"
              + (f" · {res['dropped']} AI link(s) removed by checks" if res.get('dropped') else ''))

facts, links, claims = reviewed(cid, res)

# ---------------------------------------------------------------- documents and new proofs
with st.expander(f"📄 Case documents ({len(case['sources'])}) and add new proof", expanded=False):
    cols = st.columns(2)
    for i, (sid, v) in enumerate(case['sources'].items()):
        meta = v[4] if len(v) > 4 else None
        with cols[i % 2]:
            lab = f"{sid} · {v[0]} ({v[1]})" + (f" · from {v[3]}" if len(v) > 3 and v[3] else '') + (' · 🎙️ added proof' if meta else '')
            new_text = st.text_area(lab, v[2], height=120, max_chars=MAX_CHARS, key=f'src-{cid}-{sid}')
            if new_text != v[2]:
                if sid in ss.extra.get(cid, {}):
                    ss.extra[cid][sid][2] = new_text
                else:
                    ss.extra.setdefault(cid, {})[sid] = [v[0], v[1], new_text] + list(v[3:])
                st.rerun()
            if meta and meta.get('lang') in ('ar', 'en') and meta.get('original'):
                st.markdown(rtl(meta['original'] if meta['lang'] == 'ar' else meta.get('translation', '')), unsafe_allow_html=True)
            if sid in ss.extra.get(cid, {}) and sid not in DATA['cases'][cid]['sources'] and st.button(f'Remove {sid}', key=f'rm-{cid}-{sid}'):
                ss.extra[cid].pop(sid, None); st.rerun()

    st.markdown('#### ➕ Add new proof')
    gaps_open = [g for g in core.gaps_table(claims) if not g['received']]
    gap_opts = ['(none)'] + [f"{g['record needed']} — {g['gap']}" for g in gaps_open]
    roles = list(case['parties']) + ['Record (no person)']
    tab_voice, tab_typed = st.tabs(['🎙️ Live recording (Arabic or English)', '⌨️ Typed record'])

    def add_source(label, kind, text, party, closes, meta=None):
        n = len(case['sources']) + 1
        while f'S{n}' in case['sources']:
            n += 1
        row = [label, kind, text.strip()[:MAX_CHARS], party if party != 'Record (no person)' else '']
        if meta:
            row.append(meta)
        ss.extra.setdefault(cid, {})[f'S{n}'] = row
        if closes and closes != '(none)':
            g = gaps_open[gap_opts.index(closes) - 1]
            ss.gap_rev.setdefault(cid, {})[g['gap_key']] = True
        ss.voice_draft = None
        st.rerun()

    with tab_voice:
        if not KEY:
            st.info('Live recording needs the AI to be configured.')
        else:
            v1, v2, v3 = st.columns(3)
            lang = v1.radio('Spoken language', ['ar', 'en'], format_func=lambda x: core.LANGS[x], horizontal=True, key='v-lang')
            who = v2.selectbox('Who is speaking', roles, key='v-who')
            vlabel = v3.text_input('Proof name', f'{who} recorded statement', key='v-label')
            rec, upl = st.columns(2)
            audio = rec.audio_input('Record now', key=f'v-rec-{cid}')
            upload = upl.file_uploader('…or upload a recording', type=['wav', 'mp3', 'm4a', 'ogg', 'webm', 'mp4'], key=f'v-up-{cid}')
            clip = upload or audio
            if st.button('Transcribe and translate', disabled=clip is None or runs_left() <= 0):
                data = clip.getvalue()
                if len(data) > MAX_AUDIO_MB * 1024 * 1024:
                    st.error(f'Recording is larger than {MAX_AUDIO_MB} MB. Use a shorter clip.')
                else:
                    spend_run()
                    with st.spinner('Transcribing...'):
                        text, note = core.groq_transcribe(KEY, data, getattr(clip, 'name', 'speech.wav'), lang)
                    if not text:
                        st.error(f'Could not transcribe: {note}.')
                    else:
                        other = 'en' if lang == 'ar' else 'ar'
                        with st.spinner('Translating...'):
                            tr, note2 = core.translate(KEY, MODEL, text, lang, other)
                        ss.voice_draft = {'cid': cid, 'lang': lang, 'original': text, 'translation': tr or '', 'note': note2,
                                          'who': who, 'label': vlabel}
            if runs_left() <= 0:
                st.caption('No AI runs left this session. Reload the page, or enter the presenter code.')
            d = ss.voice_draft
            if d and d['cid'] == cid:
                other = 'en' if d['lang'] == 'ar' else 'ar'
                o, t = st.columns(2)
                d['original'] = o.text_area(f"Transcript ({core.LANGS[d['lang']]})", d['original'], height=140, key='v-orig')
                d['translation'] = t.text_area(f"Translation ({core.LANGS[other]})", d['translation'], height=140, key='v-tr')
                for col, txt, lg in ((o, d['original'], d['lang']), (t, d['translation'], other)):
                    if lg == 'ar' and txt:
                        col.markdown(rtl(txt), unsafe_allow_html=True)
                closes = st.selectbox('Does this proof close a gap?', gap_opts, key='v-closes')
                ok = st.checkbox('I have checked the transcript and the translation against the recording.', key='v-ok')
                if st.button('Add as proof', type='primary', disabled=not ok):
                    english = d['original'] if d['lang'] == 'en' else d['translation']
                    if not english.strip():
                        st.error('An English version is needed to record facts.')
                    else:
                        add_source(d['label'], 'stated', english, d['who'], closes,
                                   {'lang': d['lang'], 'original': d['original'].strip(), 'translation': d['translation'].strip()})
    with tab_typed:
        t1, t2, t3 = st.columns(3)
        tlabel = t1.text_input('Proof name', 'New record', key='t-label')
        tkind = t2.radio('Kind', ['documented', 'stated'], horizontal=True, key='t-kind',
                         help='documented = a record shows it; stated = a person says it')
        twho = t3.selectbox('From', roles, key='t-who')
        ttext = st.text_area('Text (one fact per sentence)', key='t-text', height=100,
                             placeholder='e.g. Junction camera footage shows the light facing car A was red at 11:20:01.')
        tcloses = st.selectbox('Does this proof close a gap?', gap_opts, key='t-closes')
        if st.button('Add record', disabled=not ttext.strip()):
            add_source(tlabel, tkind, ttext, twho, tcloses)

# ---------------------------------------------------------------- tabs
laws = core.law_scores(DATA, cid, facts, links)
ready, ready_parts = core.readiness(facts, links, claims)
steps = core.next_steps(DATA, cid, facts, claims)
t_over, t_facts, t_comp, t_graph, t_laws, t_final = st.tabs(['📌 Overview', '🗂️ Fact index & check', '⚖️ Comparison & gaps',
                                                           '🕸️ Knowledge graph', '🔗 Laws & confidence', '✅ Final summary'])

# ---------- overview
with t_over:
    a, b = st.columns([3, 2])
    with a:
        st.markdown('#### Short summary')
        lines = core.short_summary(case, facts, claims)
        st.markdown(f"**{lines[0]}**\n\n{lines[1]}\n\n" + '\n'.join(lines[2:]))
        story = ss.story.get(cid)
        if story and story[0] == case_json:
            st.markdown('**AI story (checked):** ' + ' '.join(f"{s['sentence']} `{', '.join(s['facts'])}`" for s in story[1]))
        if st.button('Write the story with AI', disabled=not (KEY and use_ai and runs_left() > 0)):
            spend_run()
            with st.spinner('Writing...'):
                stry, note = core.ai_story(case, facts, KEY, MODEL)
            if stry:
                ss.story[cid] = (case_json, stry); st.rerun()
            st.error(f'The AI could not write it ({note}).')
    with b:
        st.markdown('#### Readiness to close')
        st.progress(ready / 100, text=f'{ready}%')
        for k, v in ready_parts.items():
            st.caption(f'{k}: {v}%')
        usable = [f for f in facts if f['usable']]
        st.markdown(f"**Allowed facts:** {sum(f['allowed'] for f in facts)} · **Not allowed:** {sum(not f['allowed'] for f in facts)} · "
                    f"**Opinions set aside:** {len(res['removed'])}")
        st.markdown('#### Laws chosen')
        for r in laws:
            if r['primary']:
                conf = f"{r['confidence']}% ({r['band']})" if r['confidence'] is not None else r['band']
                st.markdown(f"- {r['law']} — **{conf}**")
    st.markdown('#### Top hints to close the case')
    for s in steps[:4]:
        st.markdown(f"- {s['step']} · _{s['owner']}_" + (f" · needs **{s['record needed']}**" if s['record needed'] else ''))

# ---------- fact index & check
with t_facts:
    st.caption('Every fact keeps its exact quote. Set each fact to verified, disputed or rejected, or correct the wording; the '
               'comparison, graph, confidence and final summary update straight away. Not-allowed facts stay out of the record.')
    df = pd.DataFrame([{'id': f['fact_id'], 'source': f"{f['source_id']} {case['sources'][f['source_id']][0]}", 'kind': f['kind'],
                        'from': f['party'] or 'record', 'allowed': '✅' if f['allowed'] else '⛔ ' + f['excluded_reason'],
                        'status': f['status'] if f['allowed'] else 'rejected', 'fact': f['text'],
                        'note': f['note'], '_key': f['key']} for f in facts])
    edited = st.data_editor(df.drop(columns=['_key']), hide_index=True, width='stretch', key=f'fe-{cid}-{WB_HASH}',
                            disabled=['id', 'source', 'kind', 'from', 'allowed'],
                            column_config={'status': st.column_config.SelectboxColumn('status', options=core.STATUSES),
                                           'fact': st.column_config.TextColumn('fact (editable)', width='large'),
                                           'allowed': st.column_config.TextColumn('allowed?', width='medium')})
    rev = ss.fact_rev.setdefault(cid, {})
    changed = False
    for (_, row), key, f in zip(edited.iterrows(), df['_key'], facts):
        if not f['allowed']:
            continue
        cur = rev.get(key, {})
        new = {'status': row['status'], 'text': row['fact'] if row['fact'] != f['text'] or cur.get('text') else '', 'note': row['note'] or ''}
        if core.has_words(row['fact'], core.JUDGEMENT) and row['fact'] != f['text']:
            st.warning(f"{row['id']}: the new wording contains a judgement word, so the original wording is kept.")
            new['text'] = cur.get('text', '')
        if new != {**{'status': 'pending', 'text': '', 'note': ''}, **cur}:
            rev[key] = new; changed = True
    if changed:
        st.rerun()
    v = pd.Series([f['status'] for f in facts if f['allowed']]).value_counts()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric('Allowed facts', sum(f['allowed'] for f in facts)); m2.metric('Verified', int(v.get('verified', 0)))
    m3.metric('Pending', int(v.get('pending', 0))); m4.metric('Disputed', int(v.get('disputed', 0))); m5.metric('Rejected', int(v.get('rejected', 0)))
    st.markdown('**Index by source**')
    st.dataframe(pd.DataFrame([{'source': f"{sid} {sv[0]}", 'kind': sv[1], 'from': (sv[3] if len(sv) > 3 and sv[3] else 'record'),
                                'facts': ', '.join(f['fact_id'] for f in facts if f['source_id'] == sid),
                                'verified': sum(f['source_id'] == sid and f['status'] == 'verified' for f in facts),
                                'not allowed': sum(f['source_id'] == sid and not f['allowed'] for f in facts)}
                               for sid, sv in case['sources'].items()]), hide_index=True, width='stretch')
    if res['removed']:
        st.markdown('**Set aside as opinion or not in the source**')
        st.dataframe(pd.DataFrame([{'source': r.get('source_id'), 'text': r.get('quote') or r.get('text'), 'reason': r['reason']}
                                   for r in res['removed']]), hide_index=True, width='stretch')
    st.markdown('**Timeline of usable facts**')
    tl = core.timeline(case, facts)
    st.dataframe(pd.DataFrame(tl)[['when', 'fact_id', 'fact', 'source', 'kind', 'status']] if tl else pd.DataFrame(),
                 hide_index=True, width='stretch')

# ---------- comparison & gaps
with t_comp:
    st.caption('Each claim is a neutral statement about what happened. The table compares who and what supports it or goes against it.')
    comp = pd.DataFrame([{'claim': cv['claim'], 'status': cv['status'],
                          'supports (who / what)': '; '.join(f"{', '.join(it['facts'])} {'/'.join(it['parties'])}" for it in cv['for']) or '—',
                          'against (who / what)': '; '.join(f"{', '.join(it['facts'])} {'/'.join(it['parties'])}" for it in cv['against']) or '—',
                          'lean for': cv['lean_for'], 'certainty': cv['certainty'], 'open gaps': cv['open_gaps']} for cv in claims])
    if len(comp):
        st.dataframe(comp, hide_index=True, width='stretch', column_config={
            'lean for': st.column_config.ProgressColumn('lean for', min_value=0, max_value=100, format='%d%%'),
            'certainty': st.column_config.ProgressColumn('certainty', min_value=0, max_value=100, format='%d%%')})
    opts = [cv['claim'] for cv in claims] + ['✏️ Write my own claim (AI)']
    pick = st.radio('Show the evidence map for', opts, key=f'claim-{cid}')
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
        st.success(f"**{cv['claim']}** — {core.claim_sentence(cv)} Certainty {cv['certainty']}%. "
                   'This is the balance of recorded evidence, not a finding.', icon='🧭')
        N, E = core.argument_graph(cv, facts)
        show_html(core.argument_html(N, E), 640)
    st.markdown('#### Gaps — records needed')
    gt = core.gaps_table(claims)
    if gt:
        gdf = pd.DataFrame(gt)
        ged = st.data_editor(gdf.drop(columns=['gap_key']), hide_index=True, width='stretch', key=f'gaps-{cid}-{WB_HASH}',
                             disabled=['claim', 'gap', 'record needed', 'facts'],
                             column_config={'received': st.column_config.CheckboxColumn('record received?')})
        grev = ss.gap_rev.setdefault(cid, {})
        if any(bool(r) != bool(grev.get(k)) for r, k in zip(ged['received'], gdf['gap_key'])):
            for r, k in zip(ged['received'], gdf['gap_key']):
                grev[k] = bool(r)
            st.rerun()
        st.caption('Tick a gap when the record arrives, or add the record as new proof in "Case documents" and link it to the gap.')
    else:
        st.write('No gaps listed.')

# ---------- knowledge graph
with t_graph:
    st.caption(f"Centred on the {c['central']['type'].lower()}: {c['central']['name']}. Parties → what they gave → facts → laws. "
               'Gap boxes name the record still needed. Percentages on law links are confidence scores.')
    N, E = core.entity_graph(cid, case, DATA, facts, links, claims)
    show_html(core.graph_html(N, E), 700)

# ---------- laws & confidence
with t_laws:
    st.caption('Confidence = how well the recorded evidence supports a fact-to-law link: match strength 30%, record vs statement 20%, '
               'fact verified 30%, reviewer accepted 20%. Capped at 95%. It is not a probability of fault or guilt.')
    st.dataframe(pd.DataFrame([{'law / policy': r['law'], 'chosen': '★' if r['primary'] else '', 'confidence': r['confidence'],
                                'band': r['band'], 'facts': r['facts'], 'basis': r['basis']} for r in laws]),
                 hide_index=True, width='stretch',
                 column_config={'confidence': st.column_config.ProgressColumn('confidence', min_value=0, max_value=100, format='%d%%')})
    by_key = {f['key']: f for f in facts}
    if links:
        ldf = pd.DataFrame([{'fact': f"{l['fact_id']} {by_key[l['fact_key']]['text'][:90]}", 'law': core.law_label(DATA, l['law_id']),
                             'why': l['why'], 'by': l['by'], 'confidence': core.link_confidence(l, by_key[l['fact_key']])[0],
                             'decision': l['decision'], '_k': (l['fact_key'], l['law_id'])} for l in links])
        led = st.data_editor(ldf.drop(columns=['_k']), hide_index=True, width='stretch', key=f'links-{cid}-{WB_HASH}',
                             disabled=['fact', 'law', 'why', 'by', 'confidence'],
                             column_config={'decision': st.column_config.SelectboxColumn('decision', options=['pending', 'accept', 'reject']),
                                            'confidence': st.column_config.ProgressColumn('confidence', min_value=0, max_value=100, format='%d%%')})
        lrev = ss.link_rev.setdefault(cid, {})
        if any(d != lrev.get(k, 'pending') for d, k in zip(led['decision'], ldf['_k'])):
            for d, k in zip(led['decision'], ldf['_k']):
                lrev[k] = d
            st.rerun()
    with st.expander('Law texts used (plain-English summaries)'):
        for lid in core.case_law_ids(DATA, cid):
            r = core.law_row(DATA, lid)
            st.markdown(f"**{core.law_label(DATA, lid)}** — {r['summary']}  \n_{r['text_type']}_" + (f" · [source]({r['source_url']})" if r['source_url'] else ''))

# ---------- final summary
with t_final:
    st.markdown(f"<div class='final-banner'>👤 {core.HUMAN_FINAL}</div>", unsafe_allow_html=True)
    usable = [f for f in facts if f['usable']]
    final = [f for f in usable if f['status'] == 'verified']
    f1, f2, f3 = st.columns(3)
    f1.metric('Readiness to close', f'{ready}%'); f2.metric('Final (verified) facts', f'{len(final)} of {len(usable)}')
    f3.metric('Open gaps', sum(not g['received'] for g in core.gaps_table(claims)))
    st.markdown('#### Final facts')
    if not final:
        st.info('No facts verified yet. Verify facts in the "Fact index & check" tab; until then all facts are shown as unverified.')
    st.dataframe(pd.DataFrame([{'id': f['fact_id'], 'status': f['status'] + (' (edited)' if f['edited'] else ''), 'kind': f['kind'],
                                'source': f"{f['source_id']} {case['sources'][f['source_id']][0]}", 'fact': f['text'],
                                'linked law': ', '.join(sorted({l['law_id'] for l in links if l['fact_key'] == f['key'] and l['decision'] != 'reject'}))}
                               for f in (final or usable)]), hide_index=True, width='stretch')
    st.markdown('#### How it connects')
    for cn in core.connections(cid, case, facts, links, DATA):
        st.markdown(f"- {cn['path']} — **{cn['confidence']}%** ({cn['band']}, {cn['decision']})  \n  <small>{_h.escape(cn['why'])}</small>",
                    unsafe_allow_html=True)
    st.markdown('#### Confidence over laws, claims and the incident')
    cc1, cc2 = st.columns(2)
    with cc1:
        for r in laws:
            conf = f"{r['confidence']}% · {r['band']}" if r['confidence'] is not None else r['band']
            st.markdown(f"- {'★ ' if r['primary'] else ''}{r['law']}: **{conf}**  \n  <small>{_h.escape(r['basis'])}</small>", unsafe_allow_html=True)
    with cc2:
        for cv in claims:
            st.markdown(f"- {cv['claim']}: **{cv['status']}**, lean {cv['lean_for']}% for, certainty {cv['certainty']}%")
        st.markdown(f"- **Incident readiness: {ready}%** ({', '.join(f'{k} {v}%' for k, v in ready_parts.items())})")
    st.markdown('#### Hints to close the case')
    st.dataframe(pd.DataFrame(steps), hide_index=True, width='stretch')
    if c['domain'] == 'hospital' and c['central']['type'] == 'Patient':
        st.markdown('#### Evidence report for doctors (records only, time order)')
        ev = core.clinical_evidence(case, facts)
        st.dataframe(pd.DataFrame(ev)[['when', 'fact', 'source', 'status']] if ev else pd.DataFrame(), hide_index=True, width='stretch')
    st.markdown('#### Reviewer decision')
    so = ss.signoff.setdefault(cid, {})
    so['reviewer'] = reviewer
    so['decision'] = st.text_area('Your decision and reasons (your words, not the tool\'s)', so.get('decision', ''), key=f'dec-{cid}')
    so['confirmed'] = st.checkbox('I confirm this is my decision as the responsible person. The tool did not decide it.',
                                  so.get('confirmed', False), key=f'conf-{cid}')
    story = ss.story.get(cid)
    st.download_button('Download final summary (HTML)',
                       core.report_html(cid, case, DATA, facts, links, claims, laws, steps, (ready, ready_parts), so,
                                        date.today().isoformat(), story[1] if story and story[0] == case_json else None),
                       file_name=f'final_summary_{cid}.html', mime='text/html')
