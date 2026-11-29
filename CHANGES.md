# Streamlit front end — changed files

New
- streamlit_app.py — the whole front end (analysis, marking supports/loads, results, CADAIGPT chat, about)
- .streamlit/config.toml — theme, 12 MB upload limit
- .streamlit/secrets.toml.example — key template (real secrets.toml is git-ignored)
- packages.txt — system libraries for Streamlit Community Cloud (gmsh needs them)
- data/samples/ — sample plate (image + STEP) for the "try a sample" menu
- DEPLOY_STREAMLIT.md — Cloud Run vs Community Cloud, custom domain steps

Changed
- Dockerfile — starts Streamlit instead of uvicorn; copies streamlit_app.py and .streamlit/
- requirements.txt — adds streamlit, plotly, matplotlib
- .gitignore — ignores .streamlit/secrets.toml
- README.md — run instructions

Unchanged: everything in app/ (the solver). The FastAPI site still runs locally with uvicorn.
