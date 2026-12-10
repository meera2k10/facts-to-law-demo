# Facts-to-Law demo app (police, court, hospital)

The app records facts only and builds a case fact sheet and a knowledge graph. It then suggests provisions for a human reviewer to accept or reject. All cases and provision texts are synthetic.

## Voice statements in Arabic or English
Open **🎙️ Add a statement by voice**. Choose the spoken language and who is speaking, then record in the browser or upload a clip (up to 10 MB). Groq's Whisper (`whisper-large-v3-turbo`) transcribes it in that language, and the LLM translates it into the other language. You check and correct both before choosing **Add as a source**.
* Facts are recorded from the English text. The original Arabic, or the Arabic translation, stays alongside it on screen and in the report.
* Each transcription uses one of the visitor's 5 AI runs.
* The browser asks for microphone permission the first time.

## AI run limit and presenter code
Add these to the app's Secrets in share.streamlit.io (App settings → Secrets):
```
GROQ_API_KEY = "gsk_..."
OWNER_CODE = "a-private-code-only-you-know"
DEMO_AI_RUNS = 15
```
* Visitors get `DEMO_AI_RUNS` AI runs per session (each case run or voice transcription counts as one). Repeating an identical run costs nothing.
* Typing the presenter code in the sidebar removes the limit for your session.
* Reloading the page starts a new session.

## Files to upload to GitHub
`app.py`, `ftl_core.py`, `law_library_demo.csv`, `requirements.txt`, `.gitignore`, `.streamlit/config.toml`

Do not upload any file that contains your Groq key.

## Keep the code private
1. Make the GitHub repository **Private**: Settings → General → Danger Zone → Change visibility → Private. Streamlit Community Cloud can deploy from a private repo while the app link itself stays public.
2. In share.streamlit.io, open the app's **Settings → Sharing** and confirm the app is set to *public*. Only the app is public, not the code.
3. `.streamlit/config.toml` gives visitors the viewer toolbar only and hides error details, so a crash doesn't show your code.
4. `app.py` hides the menu, deploy button and footer.
5. The AI instructions, checks and Groq key stay on the server, and the page never shows the model name.

Visitors can still use the app and see its results. That is the demo. What they can't do is open your code, your prompts or your key.

## Update the app
Edit the files in GitHub, or upload new versions. The app redeploys by itself within about a minute.
