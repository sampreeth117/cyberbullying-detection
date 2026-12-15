# Contributing Guide

This repository uses a **protected `main` branch** workflow. Direct pushes to `main` are blocked—every change must go through a **Pull Request (PR)** and pass CI tests before merging.

---

## First-Time Setup

1. **Accept the GitHub Collaborator invite** sent to your GitHub account.
2. **Clone the repository:**
   ```bash
   git clone https://github.com/sampreeth117/cyberbullying-detection.git
   cd cyberbullying-detection
   ```
3. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```
4. **Train the model locally and run tests:**
   ```bash
   python -m src.train
   pytest -v
   ```

---

## Making Changes (PR Workflow)

1. **Sync with the latest `main`:**
   ```bash
   git checkout main
   git pull origin main
   ```
2. **Create a new branch for your task:**
   ```bash
   git checkout -b feature/short-description
   ```
   *(Examples: `feature/ui-improvements`, `fix/preprocessing-edge-case`, `docs/update-readme`)*
3. **Make your edits and run tests locally:**
   ```bash
   pytest -v
   ```
4. **Stage and commit your changes:**
   ```bash
   git add .
   git commit -m "Describe what you changed"
   ```
5. **Push your branch to GitHub:**
   ```bash
   git push -u origin feature/short-description
   ```
6. **Open a Pull Request on GitHub:**
   - Go to `https://github.com/sampreeth117/cyberbullying-detection`
   - Click **Compare & pull request**
   - Make sure base is `main` and compare is your branch
   - Wait for the **CI (`test`)** check to pass ✅ and request a review.
