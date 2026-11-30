# Deploying PhishGuard to GitHub & Streamlit Community Cloud

Follow these numbered steps in order after you have run the Colab notebook, unzipped `models/` and `reports/`, run `python generate_docs.py`, and verified `pytest` passes locally.

## Part 1: Initialize Git & Push to GitHub

1. Open a terminal in your `phishguard` project folder and check that `models/url_model.joblib` and `models/email_model.joblib` are each **under 50 MB** (GitHub warns at 50 MB and blocks files over 100 MB):
   ```bash
   ls -lh models/
   ```

2. Initialize a new Git repository and create your first commit:
   ```bash
   git init
   git branch -M main
   git add .
   git status
   git commit -m "Initial commit: PhishGuard URL & email detector with evaluation reports"
   ```

3. Create a new public repository on GitHub:
   - Go to https://github.com/new
   - Repository name: `phishguard`
   - Visibility: **Public** (required for free Streamlit Community Cloud)
   - Leave **Add a README**, **.gitignore**, and **License** **UNCHECKED** (you already have them).
   - Click **Create repository**.

4. Connect your local repo and push (replace `YOUR_USERNAME` with your GitHub username):
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/phishguard.git
   git push -u origin main
   ```

5. Open your GitHub repository page and click the **Actions** tab to verify that the **PhishGuard CI** (`pytest`) workflow turns green.

---

## Part 2: Deploy on Streamlit Community Cloud

6. Go to https://share.streamlit.io/ and sign in with your GitHub account.

7. Click **Create app** (top right) -> choose **Yup, I have an app** (or **Deploy a public app from GitHub**).

8. Fill in the deployment form exactly as follows:
   - **Repository:** `YOUR_USERNAME/phishguard`
   - **Branch:** `main`
   - **Main file path:** `app/app.py`
   - **App URL (optional):** choose a clean name like `phishguard-demo`

9. Click **Advanced settings...** -> confirm **Python version** is `3.11` -> click **Save**.

10. Click **Deploy!** and wait 2–4 minutes while Streamlit installs `requirements.txt` and starts the app.

11. Test all four pages in your live app (`Detector`, `Robustness Lab`, `Model Report`, `About`) and confirm there is no `DEMO ONLY` banner (unless you intentionally ran offline).

---

## Part 3: Update the Live Demo Link in `README.md`

12. Copy your live Streamlit URL (e.g., `https://phishguard-demo.streamlit.app`).

13. Open `README.md` and replace the placeholder line:
    ```markdown
    **Live Demo:** *(Replace this line with your Streamlit Community Cloud URL after following `DEPLOY.md`)*
    ```
    with your actual link, then commit and push:
    ```bash
    git add README.md
    git commit -m "Add live Streamlit Cloud demo URL to README"
    git push
    ```
