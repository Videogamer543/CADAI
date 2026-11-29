# CADAI

**Live app:** https://cadai-282761536722.us-central1.run.app

## The Problem

Before you make a part, you need to know if it is strong enough for the forces it will face. Engineers check this with stress analysis software like SolidWorks. But these tools are expensive and hard to learn, so students and hobbyists often just guess. This is a free tool that runs in a browser and shows where a part is under the most stress.

## What I built

I built a web app that takes in a CAD file (STEP) or a flat plate you draw. The user picks where the part is held in place and where the forces push on it. The app then calculates the stress across the whole part and shows it as a color map, so you can see the weak spots. Flat plates use a fast 2D solver and solid parts use a full 3D solver.

## How it works

**Method:** I used the finite element method (FEM). It breaks the part into thousands of small pieces (triangles in 2D, tetrahedrons in 3D), solves the physics equations for each piece, and then puts the results back together.

**Mesh:** The app builds the mesh automatically. In 2D it adds more small triangles in the thinnest areas, where stress is usually highest.

**Not a trained model:** I chose not to use machine learning for the stress numbers. Stress problems have exact textbook answers, and a physics solver can be checked against them. A trained model would be harder to trust and harder to check.

## Results

I tested the app on four classic problems with known textbook answers: a plate with a hole, a bending beam, a curved beam, and a thick-walled pipe.

Through the full app (uploading a STEP file), across 13 readings, the average error was 2.31% and the worst was 5.25%. 8 of the 13 were within 2%.

The solver on its own, with a fine mesh, was within 1% on all four problems. The app is less accurate on curved parts because circles turn into polygons when the file is imported. The straight beam stayed under 1% everywhere, which shows the extra error comes from importing curves, not from the physics.

**Limits:** it only does linear static analysis, so it can't handle parts that bend permanently, parts touching each other, vibration, or heat. Large 3D parts can take a few minutes to mesh.

## Sources

- Tools: Python, Streamlit, scikit-fem, SciPy, gmsh, Triangle and Google Cloud Run
- Textbook test cases: Kirsch (plate with a hole), Mc/I (beam bending), Winkler-Bach (curved beam), Lamé (thick-walled pipe)
- AI tools: Claude (Anthropic), used to help plan the project, write and explain code, and draft this README

## Run it yourself

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Streamlit opens the app at http://localhost:8501. API keys for the assistant
go in `.env` or `.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example`).
Deploying: see `DEPLOY_STREAMLIT.md`.
