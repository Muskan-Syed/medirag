# MediRAG Deployment Guide — Complete Walkthrough

This guide takes you from the unzipped repo to a **live, public medical chatbot** on Hugging Face Spaces, plus a GitHub repository, in approximately 10 minutes.

---

## Prerequisites (one-time)

- A **GitHub** account → https://github.com/signup (free)
- A **Hugging Face** account → https://huggingface.co/join (free)
- **Git** installed on your laptop → https://git-scm.com/downloads
- Python 3.10+ (only if you want to test locally first)

---

## Step 0 — Get the medical PDF dataset

The PDF (Gale Encyclopedia of Medicine, ~12 MB) is **not** bundled with this repo because it is a copyrighted textbook redistributed only for academic research. The repo includes a one-line downloader.

```bash
cd medirag-repo
pip install -r requirements.txt
python download_data.py
```

This places `data/medical_book.pdf` in the right location. Verify with `ls -la data/`.

---

## Step 1 — Push to your GitHub

> **Note:** I cannot push to GitHub for you. GitHub requires authentication with your personal access token (PAT) or password, which I am not allowed to handle. You run these commands on your own laptop.

### 1a. Create the repository on GitHub
1. Go to https://github.com/new
2. **Repository name:** `medirag-medical-chatbot`
3. Set to **Public** (required for free Hugging Face Spaces deployment)
4. Do **not** initialize with README/license/gitignore (the repo already has them)
5. Click **Create repository**

GitHub will show you a URL like: `https://github.com/YOUR-USERNAME/medirag-medical-chatbot.git`

### 1b. Push the existing code

```bash
cd medirag-repo

# The repo already has 9 commits in its .git folder; just point it at your remote
git remote remove origin 2>/dev/null    # in case one is already set
git remote add origin https://github.com/YOUR-USERNAME/medirag-medical-chatbot.git
git branch -M main
git push -u origin main
```

When prompted for a password, **use a personal access token**, not your GitHub password:
- Generate one at https://github.com/settings/tokens (classic) → check the **repo** scope → copy
- Paste it as the password

After ~30 seconds your code is live at `https://github.com/YOUR-USERNAME/medirag-medical-chatbot`.

---

## Step 2 — Deploy the live chatbot to Hugging Face Spaces

This is what gives you a real RAG chatbot answering arbitrary medical questions, accessible at a public URL.

### 2a. Create a new Space
1. Go to https://huggingface.co/new-space
2. **Space name:** `medirag-medical-chatbot`
3. **License:** MIT
4. **Space SDK:** select **Gradio**
5. **Hardware:** **CPU basic** (free tier)
6. **Visibility:** Public
7. Click **Create Space**

HF Spaces will give you a Git URL: `https://huggingface.co/spaces/YOUR-HF-USERNAME/medirag-medical-chatbot`

### 2b. Push the Space contents

```bash
# Clone the empty Space repo HF created
cd ..      # go back outside medirag-repo
git clone https://huggingface.co/spaces/YOUR-HF-USERNAME/medirag-medical-chatbot
cd medirag-medical-chatbot

# Copy the three Space files from your local repo
cp ../medirag-repo/hf_space/app.py .
cp ../medirag-repo/hf_space/requirements.txt .
cp ../medirag-repo/hf_space/README.md .

git add .
git commit -m "Initial MediRAG deployment"
git push
```

When prompted for a password, **use an HF access token**:
- Generate at https://huggingface.co/settings/tokens → **Write** scope → copy → paste as password

### 2c. Wait for the build

The Space will take **~3-5 minutes** to build for the first time. It needs to:
1. Install dependencies (gradio, langchain, faiss-cpu, transformers, torch) — ~2 min
2. Download FLAN-T5-base (~1 GB) — ~1 min
3. Download the medical PDF and build the FAISS index — ~90 sec

You can watch the live build log on the Space page. When it shows **Running**, the chatbot is live at:

> **`https://huggingface.co/spaces/YOUR-HF-USERNAME/medirag-medical-chatbot`**

Test it with a medical question like *"What are the symptoms of asthma?"* — it should retrieve from the encyclopedia and answer.

---

## Step 3 — Wire the website to the live Space (optional)

The static site `website/index.html` ships with two placeholders. Replace them with your real URLs so the website's "Open full chatbot" link works:

```bash
cd medirag-repo
sed -i 's|HF_SPACE_URL_PLACEHOLDER|https://huggingface.co/spaces/YOUR-HF-USERNAME/medirag-medical-chatbot|g' website/index.html
sed -i 's|GITHUB_URL_PLACEHOLDER|https://github.com/YOUR-USERNAME/medirag-medical-chatbot|g' website/index.html
git add website/index.html
git commit -m "wire deployed URLs into website"
git push
```

(On Windows, use a text editor's Find-and-Replace instead of `sed`.)

### Optional: also host the website on Netlify
This is **only** if you want a custom-domain mirror of the marketing page. The chatbot already works inside the HF Space — Netlify is decorative, not functional.

1. Go to https://app.netlify.com/drop
2. Drag the `medirag-repo/website/` folder onto the drop zone
3. Done — you get a free `medirag-vitap.netlify.app`-style URL

---

## Step 4 — Update the project report URLs

In `MediRAG_Phase1_Project_Report.docx`, search for the "PROJECT LINKS" section and replace the placeholders with your actual URLs:

- `<YOUR-USERNAME>` → your GitHub username
- `<YOUR-HF-USERNAME>` → your Hugging Face username

Save and the report is ready for submission.

---

## What if something goes wrong?

| Problem | Fix |
|---|---|
| `git push` rejected | Your remote already has commits. Run `git pull --rebase origin main` then push again. |
| HF Space build fails on memory | Edit `hf_space/app.py` and reduce `MAX_NEW_TOKENS` from 256 to 128. |
| Space build stuck on "Building" > 10 min | Restart the Space from its Settings menu. |
| First chatbot query slow (~30 s) | Normal — the FAISS index builds on first request. Subsequent queries are <1 s. |
| Want a smaller, faster model | In `app.py` change `LLM_MODEL = "google/flan-t5-base"` to `"google/flan-t5-small"`. |

---

## Final URL summary (replace placeholders)

```
GitHub:        https://github.com/YOUR-USERNAME/medirag-medical-chatbot
Live Chatbot:  https://huggingface.co/spaces/YOUR-HF-USERNAME/medirag-medical-chatbot
Website:       https://medirag-vitap.netlify.app          (optional)
```

These are the URLs to put in your project report and submission.
