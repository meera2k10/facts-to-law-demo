"""Streamlit front end for the EvidenceBound Facts-to-Law demo.
Deploy on Streamlit Community Cloud from a PRIVATE GitHub repo; put GROQ_API_KEY in the app's Secrets."""
import os, copy, json, hashlib
from datetime import date
import pandas as pd
import streamlit as st
import ftl_core as core

st.set_page_config(page_title='Facts-to-Law demo', page_icon='⚖️', layout='wide', initial_sidebar_state='expanded', menu_items={})

# Hide the developer menu, toolbar, deploy button and footer for visitors.
st.markdown("""<style>
#MainMenu, [data-testid="stMainMenu"], [data-testid="stDecoration"], .stDeployButton, [data-testid="stAppDeployButton"],
footer, .viewerBadge_container__1QSob, [class*="viewerBadge"] {display:none !important; visibility:hidden !important;}
</style>""", unsafe_allow_html=True)

MAX_CHARS = 1500         # per source text box

def secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)

KEY = secret('GROQ_API_KEY')
MAX_AI_RUNS = int(secret('DEMO_AI_RUNS', 15))   # per visitor session, protects the free Groq quota
OWNER_CODE = secret('OWNER_CODE')                 # presenter code: unlimited runs
MODEL = secret('GROQ_MODEL', core.DEFAULT_MODEL)
LAW = core.load_library(os.path.join(os.path.dirname(__file__), 'law_library_demo.csv'))

@st.cache_data(show_spinner=False, max_entries=200)
def cached_run(case_json, use_ai):
    return core.run_case(json.loads(case_json), LAW, KEY if use_ai else None, MODEL)

st.session_state.setdefault('ai_runs', 0)
st.session_state.setdefault('runs_done', set())   # identical repeat runs are free (served from cache)
st.session_state.setdefault('owner', False)

def runs_left():
    return 10**6 if st.session_state.owner else MAX_AI_RUNS - st.session_state.ai_runs
st.session_state.setdefault('extra', {})        # voice sources added per case
st.session_state.setdefault('voice_draft', None)
MAX_AUDIO_MB = 10

def rtl(text):
    import html as _h
    return f"<div dir='rtl' style='text-align:right;font-size:16px;line-height:1.8;padding:8px 12px;border:1px solid #ddd;border-radius:8px'>{_h.escape(text)}</div>"

# ---------------------------------------------------------------- header + sidebar
st.title('⚖️ EvidenceBound Facts-to-Law')
st.caption('Records facts only, builds a case fact sheet and graph, then suggests provisions for a human to check. It never decides fault.')
st.warning('**Demo only.** All cases and all law/policy texts here are synthetic, not UAE law. '
           'Do not paste real names, police, court or patient records — text is sent to a third-party AI service.', icon='⚠️')

with st.sidebar:
    st.subheader('Settings')
    ai_left = runs_left()
    use_ai = st.toggle('Use AI', value=bool(KEY) and ai_left > 0, disabled=not KEY or ai_left <= 0)
    if not KEY:
        st.caption('AI not configured: template mode.')
    elif st.session_state.owner:
        st.caption('Presenter mode: unlimited AI runs.')
    else:
        st.caption(f'AI runs left this session: {max(ai_left, 0)} of {MAX_AI_RUNS}')
    if OWNER_CODE and not st.session_state.owner:
        code = st.text_input('Presenter code', type='password', help='For the presenter only. Removes the run limit.')
        if code:
            if code == OWNER_CODE:
                st.session_state.owner = True; st.rerun()
            else:
                st.caption('Code not recognised.')
    reviewer = st.text_input('Reviewer name', 'Demo reviewer')
    st.divider()
    st.markdown('**How it works**\n1. Record facts with exact quotes\n2. Set aside opinions\n3. Build fact sheet and graph\n'
                '4. Search the provision library\n5. AI suggests provisions, checked\n6. Human accepts or rejects')

# ---------------------------------------------------------------- choose the use case (main page, always visible)
CASE_ICONS = {'police': '🚓 Police', 'court': '⚖️ Court', 'hospital': '🏥 Hospital'}
cid = st.radio('Choose a use case', list(core.CASES), horizontal=True, key='case-pick',
               format_func=lambda c: CASE_ICONS.get(core.CASES[c]['domain'], c))
st.caption(core.CASES[cid]['title'])

# ---------------------------------------------------------------- sources
case = copy.deepcopy(core.CASES[cid])
extra = st.session_state.extra.setdefault(cid, {})
case['sources'].update(copy.deepcopy(extra))

st.subheader('1. Case documents')
cols = st.columns(2)
for i, (sid, v) in enumerate(case['sources'].items()):
    by = f" · from {v[3]}" if len(v) > 3 and v[3] else ''
    meta = v[4] if len(v) > 4 else None
    with cols[i % 2]:
        label = f'{sid} · {v[0]} ({v[1]}){by}' + (' · 🎙️ voice' if meta else '')
        case['sources'][sid][2] = st.text_area(label, v[2], height=130, max_chars=MAX_CHARS, key=f'{cid}-{sid}')
        if meta:
            if meta['lang'] == 'ar':
                st.caption('Original spoken Arabic (kept as evidence):'); st.markdown(rtl(meta['original']), unsafe_allow_html=True)
            else:
                st.caption('Arabic translation (for Arabic readers):'); st.markdown(rtl(meta['translation']), unsafe_allow_html=True)
            if st.button(f'Remove {sid}', key=f'rm-{cid}-{sid}'):
                extra.pop(sid, None); st.session_state.pop('result', None); st.rerun()

# ---------------------------------------------------------------- voice statement
with st.expander('🎙️ Add a statement by voice — Arabic or English', expanded=False):
    if not KEY:
        st.info('Voice needs the AI to be configured.')
    else:
        st.caption('Speak or upload a short statement (synthetic demo content only). It is transcribed in the spoken language, '
                   'translated into the other language, and you check both before adding it.')
        v1, v2, v3 = st.columns(3)
        lang = v1.radio('Spoken language', ['ar', 'en'], format_func=lambda x: core.LANGS[x], horizontal=True, key='v-lang')
        roles = list(case.get('parties', {})) + ['Other']
        who = v2.selectbox('Who is speaking', roles, key='v-who')
        vlabel = v3.text_input('Source name', f'{who} voice statement', key='v-label')
        rec, up = st.columns(2)
        audio = rec.audio_input('Record now', key=f'v-rec-{cid}')
        upload = up.file_uploader('…or upload a recording', type=['wav', 'mp3', 'm4a', 'ogg', 'webm', 'mp4'], key=f'v-up-{cid}')
        clip = upload or audio
        left = runs_left()
        if st.button('Transcribe and translate', disabled=clip is None or left <= 0):
            data = clip.getvalue()
            if len(data) > MAX_AUDIO_MB * 1024 * 1024:
                st.error(f'Recording is larger than {MAX_AUDIO_MB} MB. Use a shorter clip.')
            else:
                if not st.session_state.owner:
                    st.session_state.ai_runs += 1
                with st.spinner('Transcribing...'):
                    text, note = core.groq_transcribe(KEY, data, getattr(clip, 'name', 'speech.wav'), lang)
                if not text:
                    st.error(f'Could not transcribe: {note}.')
                else:
                    other = 'en' if lang == 'ar' else 'ar'
                    with st.spinner('Translating...'):
                        tr, note2 = core.translate(KEY, MODEL, text, lang, other)
                    st.session_state.voice_draft = {'cid': cid, 'lang': lang, 'original': text, 'translation': tr or '',
                                                    'note': note2, 'who': who, 'label': vlabel}
        if left <= 0:
            st.caption('No AI runs left this session. Reload the page to start a new session, or enter the presenter code in the sidebar.')

        d = st.session_state.voice_draft
        if d and d['cid'] == cid:
            other = 'en' if d['lang'] == 'ar' else 'ar'
            if not d['translation']:
                st.warning(f"Translation failed ({d['note']}). You can type it below.")
            o, t = st.columns(2)
            d['original'] = o.text_area(f"Transcript ({core.LANGS[d['lang']]})", d['original'], height=150, key='v-orig')
            d['translation'] = t.text_area(f"Translation ({core.LANGS[other]})", d['translation'], height=150, key='v-tr')
            if d['lang'] == 'ar' and d['original']:
                o.markdown(rtl(d['original']), unsafe_allow_html=True)
            if other == 'ar' and d['translation']:
                t.markdown(rtl(d['translation']), unsafe_allow_html=True)
            ok = st.checkbox('I have checked the transcript and the translation against the recording.', key='v-ok')
            if st.button('Add as a source', type='primary', disabled=not ok):
                english = d['original'] if d['lang'] == 'en' else d['translation']
                if not english.strip():
                    st.error('An English version is needed to record facts. Add the translation first.')
                else:
                    n = len(case['sources']) + 1
                    while f'S{n}' in case['sources']:
                        n += 1
                    party = d['who'] if d['who'] != 'Other' else ''
                    extra[f'S{n}'] = [d['label'], 'stated', english.strip()[:MAX_CHARS], party,
                                      {'lang': d['lang'], 'original': d['original'].strip(),
                                       'translation': d['translation'].strip()}]
                    st.session_state.voice_draft = None
                    st.session_state.pop('result', None)
                    st.rerun()

if st.button('Record facts and build the fact sheet', type='primary'):
    case_json = json.dumps(case, sort_keys=True)
    run_id = hashlib.md5((case_json + str(use_ai)).encode()).hexdigest()
    if use_ai and run_id not in st.session_state.runs_done and not st.session_state.owner:
        st.session_state.ai_runs += 1
    st.session_state.runs_done.add(run_id)
    with st.spinner('Working...'):
        st.session_state['result'] = (cid, case_json, cached_run(case_json, use_ai))

res_state = st.session_state.get('result')
if not res_state or res_state[0] != cid:
    st.info('Edit the documents if you like, then press the button.')
    st.stop()

_, case_json, res = res_state
case = json.loads(case_json)
key_hash = hashlib.md5(case_json.encode()).hexdigest()
st.caption(f"Mode: {'AI' if res['modes']['facts'] == 'Groq' else 'template'}")

c1, c2, c3, c4 = st.columns(4)
c1.metric('Facts recorded', len(res['facts'])); c2.metric('Opinions set aside', len(res['removed']))
c3.metric('Provisions to check', len(res['links'])); c4.metric('AI links rejected by checks', len(res['bad_links']))

# Review decisions live in session state so every tab uses the same ones.
table = core.link_table(res, LAW)
dec_key = f'dec-{key_hash}'
if dec_key in st.session_state and len(st.session_state[dec_key]) == len(table):
    table['decision'] = st.session_state[dec_key]

tab_story, tab_arg, tab_sheet, tab_graph, tab_review = st.tabs(['📖 What happened & next', '⚖️ Evidence for & against',
                                                                  '📋 Fact sheet', '🕸️ Knowledge graph', '✅ Review provisions'])

# ---------------------------------------------------------------- review (built first so decisions apply everywhere)
with tab_review:
    st.caption('Set each suggestion to accept or reject. Nothing counts as accepted until a reviewer says so.')
    if table.empty:
        st.write('No provisions matched.')
    else:
        edited = st.data_editor(table, hide_index=True, width='stretch', disabled=[c for c in table.columns if c != 'decision'],
                                column_config={'decision': st.column_config.SelectboxColumn('decision', options=['pending', 'accept', 'reject'])},
                                key=f'review-{key_hash}')
        st.session_state[dec_key] = list(edited['decision'])
        table = edited
    if res['bad_links']:
        with st.expander(f"AI suggestions rejected by the citation check ({len(res['bad_links'])})"):
            st.dataframe(pd.DataFrame(res['bad_links']), width='stretch')
    with st.expander('Provision library used'):
        st.dataframe(LAW[LAW['domain'] == case['domain']][['article_id', 'law_name', 'article_no', 'heading', 'text', 'official']],
                     hide_index=True, width='stretch')

fs = core.fact_sheet(case, res, table)

# ---------------------------------------------------------------- story, gaps, next steps
sum_key = f'sum-{key_hash}'
with tab_story:
    st.info('Suggestions only. Whether an offence, breach or error happened is decided by the police, prosecutor, '
            'court or responsible clinician — not by this tool.', icon='ℹ️')
    left = runs_left()
    b1, b2 = st.columns([1, 3])
    if b1.button('Write with AI', disabled=not (KEY and use_ai and left > 0),
                 help='Uses one AI run. Reflects your current accept/reject decisions.'):
        if not st.session_state.owner:
            st.session_state.ai_runs += 1
        with st.spinner('Writing summary and next steps...'):
            st.session_state[sum_key] = core.summarise(case, res, table, KEY, MODEL)
    summary = st.session_state.get(sum_key) or core.template_summary(case, res, table)
    b2.caption(f"Written by: {'AI, checked' if summary['mode'] == 'AI' else 'template rules'}"
               + (f" · {summary['dropped']} AI sentence(s) removed by the checks" if summary.get('dropped') else ''))
    cite = lambda it: ' `' + ', '.join(it.get('facts', []) + it.get('provisions', [])) + '`'
    st.markdown('#### What happened')
    st.markdown(' '.join(x['sentence'] + cite(x) for x in summary['story']) or 'No dated facts to tell the story.')
    if summary['gaps']:
        st.markdown('#### Gaps in the evidence')
        st.markdown('\n'.join(f"- {x['gap']}{cite(x)}" for x in summary['gaps']))
    if summary['next_steps']:
        st.markdown('#### Suggested next steps')
        st.dataframe(pd.DataFrame([{'#': i, 'step': x['step'], 'owner': x.get('owner', ''), 'why': x.get('why', ''),
                                    'facts': ', '.join(x['facts']), 'provisions': ', '.join(x.get('provisions', []))}
                                   for i, x in enumerate(summary['next_steps'], 1)]), hide_index=True, width='stretch')

# ---------------------------------------------------------------- fact sheet
with tab_sheet:
    st.markdown(f"### {cid}: {case['title']}")
    st.markdown('**Parties**')
    st.dataframe(pd.DataFrame([{'role': p['role'], 'name': p['name'], 'gave sources': ', '.join(p['sources']) or '—',
                                'facts': ', '.join(p['facts']) or '—'} for p in fs['parties']]), hide_index=True, width='stretch')
    st.markdown('**Timeline**')
    if fs['timeline']:
        st.dataframe(pd.DataFrame(fs['timeline'])[['when', 'fact', 'source', 'kind']], hide_index=True, width='stretch')
    else:
        st.write('No dated facts.')
    a, b = st.columns(2)
    with a:
        st.markdown('**What people say** (stated)')
        st.dataframe(pd.DataFrame([{'id': f['fact_id'], 'fact': f['text'], 'source': f['source_id']} for f in fs['stated']]),
                     hide_index=True, width='stretch')
    with b:
        st.markdown('**What records show** (documented)')
        st.dataframe(pd.DataFrame([{'id': f['fact_id'], 'fact': f['text'], 'source': f['source_id']} for f in fs['documented']]),
                     hide_index=True, width='stretch')
    st.markdown('**Evidence**')
    st.dataframe(pd.DataFrame([{'id': e['id'], 'item': e['label'], 'kind': e['kind'], 'from': e['from'], 'facts': ', '.join(e['facts'])}
                               for e in fs['evidence']]), hide_index=True, width='stretch')
    if fs['removed']:
        st.markdown('**Set aside as opinion or ungrounded** — not part of the record')
        st.dataframe(pd.DataFrame([{'source': r.get('source_id'), 'text': r.get('quote') or r.get('text'), 'reason': r['reason']}
                                   for r in fs['removed']]), hide_index=True, width='stretch')
    if fs['provisions']:
        st.markdown('**Provisions to check**')
        st.dataframe(pd.DataFrame(fs['provisions'])[['fact_id', 'article_id', 'provision', 'decision']], hide_index=True, width='stretch')

# ---------------------------------------------------------------- evidence for and against a claim
with tab_arg:
    st.caption('Pick a claim about what happened. Green arrows = facts that support it, red = facts against it, '
               'amber = gaps. Hover a dot to read the fact.')
    options = [c for c, _ in core.CLAIMS.get(cid, [])] + ['✏️ Write my own claim (AI)']
    pick = st.radio('Claim', options, key=f'claim-{cid}')
    arg, dropped = None, 0
    if pick.startswith('✏️'):
        own = st.text_input('Your claim (a neutral statement about what happened)', key=f'own-{cid}',
                            placeholder='e.g. The window was broken before the victim returned.')
        arg_key = f'arg-{key_hash}-{hashlib.md5(own.encode()).hexdigest()}'
        if st.button('Weigh the evidence with AI', disabled=not (own and KEY and use_ai and runs_left() > 0)):
            if not st.session_state.owner:
                st.session_state.ai_runs += 1
            with st.spinner('Weighing...'):
                got, note, dropped = core.ai_argument(case, own, res, KEY, MODEL)
            st.session_state[arg_key] = (got, dropped) if got else None
            if not got:
                st.error(f'The AI could not answer ({note}).')
        if st.session_state.get(arg_key):
            arg, dropped = st.session_state[arg_key]
    else:
        idx = options.index(pick)
        arg_key = f'arg-{key_hash}-{idx}'
        if st.button('Re-check with AI', disabled=not (KEY and use_ai and runs_left() > 0), help='Uses one AI run.'):
            if not st.session_state.owner:
                st.session_state.ai_runs += 1
            with st.spinner('Weighing...'):
                got, note, d = core.ai_argument(case, pick, res, KEY, MODEL)
            if got:
                st.session_state[arg_key] = (got, d)
            else:
                st.error(f'The AI could not answer ({note}); showing the rule-based view.')
        arg, dropped = st.session_state.get(arg_key) or (core.template_argument(cid, idx, res), 0)
    if arg:
        st.markdown(f"**Claim:** {arg['claim']}")
        st.success(core.argument_summary(arg, res), icon='🧭')
        if arg.get('ai_summary'):
            st.caption('AI summary: ' + arg['ai_summary'])
        st.caption(f"Weighed by: {'AI, checked' if arg['mode'] == 'AI' else 'rules'}"
                   + (f' · {dropped} AI item(s) removed by the checks' if dropped else '')
                   + ' · This shows the balance of recorded evidence, not a finding.')
        N, E = core.argument_graph(arg, res)
        html_arg = core.argument_graph_html(N, E)
        if hasattr(st, 'iframe'):
            st.iframe(html_arg, height=680)
        else:
            import streamlit.components.v1 as components
            components.html(html_arg, height=680)
        cf, ca, cg = st.columns(3)
        facts_by_id = {f['fact_id']: f for f in res['facts']}
        for col, k, title in ((cf, 'for', '✅ Supports'), (ca, 'against', '❌ Goes against'), (cg, 'gap', '❓ Gaps')):
            col.markdown(f'**{title}**')
            for it in arg[k]:
                kinds = {facts_by_id[f]['kind'] for f in it['facts'] if f in facts_by_id}
                tag = 'record' if kinds == {'documented'} else 'statement' if kinds == {'stated'} else 'mixed'
                col.markdown(f"- {it['reason']} `{', '.join(it['facts'])}`" + (f' · _{tag}_' if k != 'gap' else ''))
            if not arg[k]:
                col.caption('None recorded.')

# ---------------------------------------------------------------- graph
with tab_graph:
    st.caption('Case in the centre → parties → what each gave → facts → provisions to check. Dashed = not yet accepted or set aside. Hover a dot for its text.')
    N, E = core.graph_data(cid, case, res, table)
    html_graph = core.graph_html(N, E)
    if hasattr(st, 'iframe'):
        st.iframe(html_graph, height=620)
    else:
        import streamlit.components.v1 as components
        components.html(html_graph, height=620)

st.download_button('Download fact sheet and report (HTML)', core.report_html(cid, case, res, table, reviewer, date.today().isoformat(), fs, summary),
                   file_name=f'fact_sheet_{cid}.html', mime='text/html')
