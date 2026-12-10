"""Streamlit front end for the EvidenceBound Facts-to-Law demo.
Deploy free on Streamlit Community Cloud; put GROQ_API_KEY in the app's Secrets, never in the code."""
import os, copy, json, hashlib
from datetime import date
import streamlit as st
import ftl_core as core

st.set_page_config(page_title='Facts-to-Law demo', page_icon='⚖️', layout='wide')

MAX_AI_RUNS = 5          # per visitor session, protects the free Groq quota
MAX_CHARS = 1500         # per source text box

def secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)

KEY = secret('GROQ_API_KEY')
MODEL = secret('GROQ_MODEL', core.DEFAULT_MODEL)
LAW = core.load_library(os.path.join(os.path.dirname(__file__), 'law_library_demo.csv'))

@st.cache_data(show_spinner=False, max_entries=200)
def cached_run(case_json, use_ai):
    case = json.loads(case_json)
    return core.run_case(case, LAW, KEY if use_ai else None, MODEL)

st.session_state.setdefault('ai_runs', 0)

# ---------------------------------------------------------------- header
st.title('⚖️ EvidenceBound Facts-to-Law')
st.caption('Records facts only, then suggests which provisions a human reviewer should read. It never decides fault.')
st.warning('**Demo only.** All cases and all law/policy texts here are synthetic, not UAE law. '
           'Do not paste real names, court records or patient data — text is sent to a third-party AI service.', icon='⚠️')

with st.sidebar:
    st.subheader('Settings')
    cid = st.radio('Demo case', list(core.CASES), format_func=lambda c: core.CASES[c]['title'])
    ai_left = MAX_AI_RUNS - st.session_state.ai_runs
    use_ai = st.toggle('Use Groq AI', value=bool(KEY) and ai_left > 0, disabled=not KEY or ai_left <= 0)
    st.caption(f"Model: `{MODEL}`" if KEY else 'No Groq key set: template mode.')
    st.caption(f'AI runs left this session: {max(ai_left, 0)}')
    reviewer = st.text_input('Reviewer name', 'Demo reviewer')
    st.divider()
    st.markdown('**How it works**\n1. Extract facts with exact quotes\n2. Remove opinions and ungrounded facts\n'
                '3. Search the provision library\n4. AI links facts to retrieved provisions only\n'
                '5. Reject invented or judgemental links\n6. Human accepts or rejects')

# ---------------------------------------------------------------- sources
case = copy.deepcopy(core.CASES[cid])
st.subheader('1. Case documents')
cols = st.columns(2)
for i, (sid, (label, kind, text)) in enumerate(case['sources'].items()):
    with cols[i % 2]:
        case['sources'][sid][2] = st.text_area(f'{sid} · {label} ({kind})', text, height=130, max_chars=MAX_CHARS, key=f'{cid}-{sid}')

if st.button('Record facts and find provisions', type='primary'):
    case_json = json.dumps(case, sort_keys=True)
    if use_ai:
        st.session_state.ai_runs += 1
    with st.spinner('Working...'):
        st.session_state['result'] = (cid, case_json, cached_run(case_json, use_ai))

res_state = st.session_state.get('result')
if not res_state or res_state[0] != cid:
    st.info('Edit the documents if you like, then press the button.')
    st.stop()

_, case_json, res = res_state
case = json.loads(case_json)
st.caption(f"Facts: **{res['modes']['facts']}** · Links: **{res['modes']['links']}**")

# ---------------------------------------------------------------- results
st.subheader('2. Recorded facts')
c1, c2, c3 = st.columns(3)
c1.metric('Facts kept', len(res['facts'])); c2.metric('Removed', len(res['removed'])); c3.metric('Links rejected by checks', len(res['bad_links']))
st.dataframe([{k: f[k] for k in ('fact_id', 'kind', 'source_id', 'text')} for f in res['facts']], hide_index=True, width='stretch')
if res['removed']:
    with st.expander(f"Removed as opinion or ungrounded ({len(res['removed'])})", expanded=True):
        st.dataframe([{'source': r.get('source_id'), 'text': r.get('quote') or r.get('text'), 'reason': r['reason']} for r in res['removed']],
                     hide_index=True, width='stretch')

st.subheader('3. Candidate provisions — your review')
table = core.link_table(res, LAW)
if table.empty:
    st.write('No provisions matched.'); st.stop()
edited = st.data_editor(table, hide_index=True, width='stretch', disabled=[c for c in table.columns if c != 'decision'],
                        column_config={'decision': st.column_config.SelectboxColumn('decision', options=['pending', 'accept', 'reject'])},
                        key=f'review-{hashlib.md5(case_json.encode()).hexdigest()}')
if res['bad_links']:
    with st.expander(f"AI links rejected by the citation check ({len(res['bad_links'])})"):
        st.dataframe(res['bad_links'], width='stretch')

with st.expander('Provision library used'):
    st.dataframe(LAW[LAW['domain'] == case['domain']][['article_id', 'law_name', 'article_no', 'heading', 'text', 'official']],
                 hide_index=True, width='stretch')

st.download_button('Download report (HTML)', core.report_html(cid, case, res, edited, reviewer, date.today().isoformat()),
                   file_name=f'report_{cid}.html', mime='text/html')
