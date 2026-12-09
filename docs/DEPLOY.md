# Hosting ReorderDesk (so it doesn't run on your laptop)

**What runs where**

| Piece | Where | Why |
|---|---|---|
| The app (Python / Streamlit) | **Streamlit Community Cloud** (free) | Streamlit needs a server that stays running. Netlify and Vercel (what the alumni site uses) only host websites and short functions, so they can't run it. Supabase is a database, not an app host. |
| Companies, saved files, settings | **Supabase Storage** (private bucket `reorderdesk`, created automatically) | Survives restarts; only the server's secret key can read it. |
| History of submitted weeks | **Supabase database** (tables from `supabase/schema.sql`) | Already set up. |
| AI | **Claude API** with an API key | The `ant` sign-in only works on your own computer. |

The alumni site (`talentbase2`) uses the same idea: Netlify for the website, Supabase for the data.

## One-time setup (about 15 minutes)

1. **Put the code on GitHub.** Create a new *private* repository on github.com (e.g. `reorderdesk`), then in this folder:
   ```bash
   git init && git add . && git commit -m "ReorderDesk"
   git branch -M main
   git remote add origin https://github.com/<your-username>/reorderdesk.git
   git push -u origin main
   ```
   `.gitignore` keeps `.env`, `.venv/` and `outputs/` out of GitHub. Check `git status` shows no `.env` before pushing.

2. **Get a Claude API key.** platform.claude.com → API keys → Create key (in the ITP 4410 workspace).
   Under Limits, set a **monthly spend limit** (e.g. $10). A full weekly cycle costs about $0.08.

3. **Deploy.** share.streamlit.io → sign in with GitHub → **Create app** → pick the repo, branch `main`,
   main file `app.py`, Python 3.12. Under **Advanced settings → Secrets**, paste
   `.streamlit/secrets.toml.example` with your real values. Click **Deploy**.

4. **Share the link** (`https://<something>.streamlit.app`) and the access code. Each group or store
   creates its own company and only sees its own files, settings and history.

## Updating
Push to GitHub (`git add . && git commit -m "..." && git push`); the app redeploys in about a minute.

## Good to know
- Free apps go to sleep after a few days with no visitors; the first visit wakes them in about 30 seconds.
- The app's own disk is wiped on every restart. That's fine: everything that matters is in Supabase.
- Without Supabase settings, companies are saved in `outputs/companies/` on the machine running the app
  (fine on a laptop, lost on Streamlit Cloud).
- Signing in lasts for the browser tab. A page refresh asks for the company password again, but saved
  files and settings are kept.
