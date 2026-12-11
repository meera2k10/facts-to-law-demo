# EvidenceBound Facts-to-Law: court and hospital workspace

**Human decision is final.** The app records facts and suggests links to laws. It does not decide fault, guilt or liability.

## What it does (version 4: Brief → Evidence → Requests → Decide)
**Today's worklist:** open court and hospital cases by priority and due date, with a readiness bar. One case (LAB-2026-305) opens half-reviewed, so progress is visible in the demo.

**I am the…** role picker:
- Court: customer's lawyer, judge or case officer, investigator
- Hospital: quality lead, treating doctor or nurse, HR or operations manager

The role changes the next steps and the "your next move" line.

**📝 Brief** (one screen)
- What happened, what's disputed, what's missing (the records needed), what's at stake and the deadline. Labour cases also get an end-of-service estimate under Art. 51 (21 days a year for 5 years, 30 days after, capped at 2 years).
- **Assessment of the evidence (not a decision):** for each claim, "Most likely yes", "Most likely not" or "Unclear", with High, Medium or Low confidence, the reasons, the strongest point against, and the record that would settle it. Official and independent records weigh more than interested parties. A claim resting only on an interested party's word is marked "Unclear". "Refine with AI" rewrites it; any sentence citing unknown facts or using verdict words is removed.
- **Key conflicts:** where sources disagree, side by side, with which side has the stronger evidence.
- Arabic version of the brief (AI translation).

**🔎 Evidence**
- **Evidence board** for every case, like a police case board: people, records, records still needed (dashed), the pinned key question and the law or policy, joined by labelled strings. Red dashed strings mark conflicts. Click a card to follow its connections, use the timeline buttons to light up each moment, drag cards, or switch to a text list (screen readers). Gap cards show the request status (not requested, requested, overdue, received, reviewed). Laws whose article number is not confirmed are left off the board.
- **Claim cards** (expandable): who raised the claim and against whom, what's at stake, the evidence for and against side by side with the source and its reliability, a conflict line when both sides have evidence, the assessment, the expected standard (only established articles and internal policies), and **evidence tests**. Example: for "the claimant did not return the laptop" the tests are the IT asset register, the laptop's last network connection (date, IP, place), the office entrance camera and logins after exit by device ID, each with what a result would mean for each side.
- 5 key facts with their exact quotes.
- Check and edit all facts: verified, disputed or rejected, with wording correction. Changes update everything.
- Argument graph for any claim, including your own claim weighed by AI, and records still needed with a "received?" tick.
- Star graph of all facts, centred on the customer, patient, employee or department.
- Case documents and new proof: live recording in Arabic or English, or a typed record. New proof can close a gap.

**📥 Requests**
- Press **Request** on an evidence test. The record, the department and the minimum scope are pre-filled; the analyst sets the due date, priority, format and an optional note, and must confirm the scope is the minimum needed (PDPL Art. 5). Judgement words are blocked.
- Status: requested → in progress → received → reviewed; open requests past their due date show as overdue. A copy-ready request text is available for departments not on the system.
- **Department inbox (demo):** pick a department (IT, Security, a bank, HR…) to see only its requests: record, scope, due date and format, with no case story. The department starts work and sends a plain-fact result.
- The analyst reviews the result (supports the claim, goes against it, or inconclusive). It is added as an official record, closes the matching gap, updates the claim card, assessment, board and readiness, and is logged in the audit trail.
- The demo opens with two laptop requests in LAB-2026-305: the IT asset record (received, to review) and the entrance camera (overdue).

**✅ Decide**
- Law confidence: the average across all of a law's links, so it rises as you verify facts and accept links. Capped at 95%.
- Decision options, each with its supporting and opposing facts. You choose, write your reasons and confirm.
- Audit trail of every change.
- Evidence report for doctors in patient cases.
- Downloadable decision record (HTML).

**Human decision is final.** The banner appears in the app and in every report.

## Files for GitHub
`app.py`, `ftl_core.py`, `Facts_to_Law_Scenarios.xlsx` (16 sheets, including BoardNodes, BoardEdges, Timeline and EvidenceTests), `requirements.txt`, `.gitignore`, `.streamlit/config.toml`
(`scenario_data.py` and `build_workbook.py` rebuild the workbook; they are optional. `law_library_demo.csv` is no longer used.)

## Secrets (Streamlit: App settings → Secrets)
```
GROQ_API_KEY = "gsk_..."
OWNER_CODE = "your-private-code"
DEMO_AI_RUNS = 15
```
Without a key, the app runs fully in rule-based mode.

## Edit the scenarios
Open `Facts_to_Law_Scenarios.xlsx`. The ReadMe sheet explains each sheet and has an example row. Upload your edited workbook from the sidebar, or replace the file in GitHub.
`due_in_days` counts from the day the app is opened (0 = today), so the demo always has cases due today.

## Law references
The workbook gives real UAE law names and article numbers with **plain-English summaries, not the official text**:
- Federal Law 5/1985 Art. 246 and Federal Decree-Law 25/2025 Art. 4(1) (the new Civil Transactions Law, in force 1 June 2026, is not retroactive)
- Federal Decree-Law 34/2021 Art. 40 (electronic fraud)
- Federal Decree-Law 45/2021 Art. 5 (personal data)
- Federal Decree-Law 14/2024 Art. 5 and the penalties chapter (traffic)
- Federal Decree-Law 33/2021 Arts. 25 (deductions from wages only in the listed cases), 51, 53, 54 (labour)
- Federal Decree-Law 4/2016 Arts. 6, 8 (medical liability)
- Federal Law 2/2019 Art. 4 (health data)
- Federal Law 6/2023 Art. 5 (licensing of nurses and other non-physicians)

The Laws sheet has an `established` column: yes (article confirmed), policy (internal policy) or no (not confirmed; hidden from claim cards and the board, e.g. the red-light penalty article). Hospital policy rows are synthetic. Check the official text on uaelegislation.gov.ae before any real use.

## Keep the code private
Make the GitHub repo private. `config.toml` keeps the viewer-only toolbar and hides error details.
