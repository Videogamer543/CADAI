# Deploying the Streamlit version of CADAI

`streamlit_app.py` is now the front end. It calls the solver in `app/` directly,
so the numbers are the same as the old site's.

> **Status, 2027-01-02:** the live site is on Streamlit Community Cloud
> (Option B). The Google Cloud project was deleted, so Option A no longer
> describes anything running; it is kept in case you want that host again, and
> would need a new or restored project first.

| | Streamlit Community Cloud | Google Cloud Run (deleted) |
|---|---|---|
| Address | `yourname.streamlit.app` (a subdomain you pick) | `cadai-….run.app`, **or your own domain** (e.g. `cadai.app`) |
| Your own domain | **Not supported** | Yes (domain mapping, below) |
| Cost | Free | Pay for use (pennies at low traffic, plus min-instances if kept on) |
| Power | Shared, memory-limited, sleeps when idle | You choose (2 GiB / 2 CPU recommended) |
| Big 3D STEP parts | May hit the memory limit | Fine |

**If "a domain" means your own name like `cadai.app`, use Cloud Run.**
Community Cloud only gives `something.streamlit.app`.

---

## Option A — Cloud Run (not in use; needs a Google Cloud project)

The Dockerfile now starts Streamlit instead of uvicorn, so your existing
push-to-deploy keeps working. In Cloud Shell:

```bash
cd ~
ls ~/cadai_streamlit*            # Cloud Shell never overwrites: repeats become (1), (2)
unzip -o 'cadai_streamlit.zip'
cp -r cadai_streamlit/. ~/CADAI-cloud/
cd ~/CADAI-cloud && git status --short      # expect the files listed in CHANGES.md
git add -A && git commit -m "Streamlit front end" && git push
```

Streamlit uses a websocket and keeps each visitor's session in memory, so turn
on session affinity once (the build trigger doesn't change these settings):

```bash
gcloud run services update cadai --region us-central1 \
  --session-affinity --memory 2Gi --cpu 2 --timeout 600 \
  --min-instances 1 --cpu-boost
```

Wait for the new image as before, then hard-refresh (Ctrl+Shift+R):

```bash
until gcloud run services describe cadai --region us-central1 \
  --format='value(spec.template.spec.containers[0].image)' \
  | grep -q $(git rev-parse --short HEAD); do echo "not live yet..."; sleep 30; done
```

Your keys (GROQ_API_KEY etc.) are already Cloud Run environment variables, and
the app reads them from there. Nothing to re-enter.

### Your own domain on Cloud Run

1. Buy a domain from any registrar (Cloudflare, Namecheap, Squarespace…).
2. Verify you own it: `gcloud domains verify cadai.app` (opens Search Console).
3. Map it:
   ```bash
   gcloud beta run domain-mappings create --service cadai \
     --domain cadai.app --region us-central1
   ```
4. Add the DNS records it prints at your registrar. The HTTPS certificate is
   issued automatically, usually within about 15 minutes (up to 24 hours).

Domain mapping is a Google "preview" feature but is available in us-central1.
The fully supported alternative is putting a load balancer in front, which
costs roughly $18/month extra — not worth it at this stage.

---

## Option B — Streamlit Community Cloud (free, `*.streamlit.app`)

1. Push the repo to GitHub (it already is: Videogamer543/CADAI).
2. Go to share.streamlit.io → **Create app** → pick the repo, branch `main`,
   main file `streamlit_app.py`. Under **Advanced settings** choose Python 3.11
   and pick a subdomain, e.g. `cadai`.
3. In **Advanced settings → Secrets**, paste the lines from
   `.streamlit/secrets.toml.example` with your real keys.
4. Deploy. `requirements.txt` installs the Python packages and `packages.txt`
   installs the system libraries gmsh needs.

Free apps sleep after a period with no visitors; the first visitor after that
waits for it to wake.

---

## Running it on your own computer

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Keys go in `.env` (as before) or `.streamlit/secrets.toml`.

## What happened to the old pieces

- `static/index.html` + `app/main.py` (FastAPI): still in the repo and still
  work locally with `uvicorn app.main:app`, but no longer what's deployed.
- Lovable (`src/`, `supabase/`, `package.json`, `bun.lock`, `vite.config.ts`,
  `components.json`, `tsconfig.json`, `eslint.config.js`, `bunfig.toml`,
  `.prettier*`, `.lovable/`, `AGENTS.md`): unused now. To remove them:
  ```bash
  git rm -r src supabase public .lovable package.json bun.lock bunfig.toml \
    vite.config.ts components.json tsconfig.json eslint.config.js \
    .prettierrc .prettierignore AGENTS.md
  git commit -m "remove Lovable front end" && git push
  ```
  Do this only after you've disconnected the repo from Lovable, so Lovable
  doesn't try to sync the deletion.
