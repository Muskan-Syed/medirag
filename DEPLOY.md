# MediRAG · Complete Deployment Guide

You have **three things to deploy**, and the order matters because each step gives you a URL the next step uses.

```
   1. GitHub        →    2. Hugging Face Space      →    3. Netlify website
   (source repo)         (live RAG chatbot)              (frontend that
                                                         links to HF Space)
```

**Total time: ~10–15 minutes.** Everything is free.

---

## STEP 1 — Push to GitHub  (3 min)

You need a **Personal Access Token (PAT)** because GitHub no longer accepts password authentication for git push.

### 1a. Create a PAT
1. Go to https://github.com/settings/tokens/new
2. Note: `medirag-deploy`
3. Expiration: 30 days
4. Scope: tick **repo** (full control of private repositories)
5. Click **Generate token**
6. **Copy the token immediately** — you'll never see it again. It looks like `ghp_xxxxxxxxxxxxxxxxxxxx`.

### 1b. Create the repo on GitHub
1. Go to https://github.com/new
2. Repository name: `medical-chatbot-rag`
3. Public or Private (your choice — public is fine)
4. **Do NOT** check "Initialize with README"
5. Click **Create repository**

### 1c. Push from your computer
```bash
# Unzip the project somewhere convenient
cd ~/Downloads
unzip medirag-repo.zip
cd medirag-repo

# Point to your new GitHub repo (replace YOUR-USERNAME)
git remote add origin https://github.com/YOUR-USERNAME/medical-chatbot-rag.git
git branch -M main
git push -u origin main
```

When prompted:
- Username: `YOUR-USERNAME`
- Password: **paste the PAT** (not your GitHub password)

✓ Your repo is now at `https://github.com/YOUR-USERNAME/medical-chatbot-rag`. Save this URL — you'll need it.

---

## STEP 2 — Deploy live chatbot to Hugging Face Spaces  (5 min)

This deploys the **real RAG backend** that can answer any question from the 637-page medical PDF.

### 2a. Create a Hugging Face account
1. Go to https://huggingface.co/join (free, takes 30 sec)
2. Confirm your email

### 2b. Create a new Space
1. Go to https://huggingface.co/new-space
2. Owner: your username
3. Space name: `medirag-medical-chatbot`
4. License: **MIT**
5. Select the **Gradio** SDK
6. Hardware: **CPU basic — Free** (default)
7. Visibility: **Public**
8. Click **Create Space**

### 2c. Upload the files
**Easiest method — web UI:**
1. On your new Space page, click the **Files** tab
2. Click **+ Add file → Upload files**
3. From your computer, drag in **all three files** from `medirag-repo/hf_space/`:
   - `app.py`
   - `requirements.txt`
   - `README.md` ← important, this configures the Space
4. Commit message: "Initial deployment"
5. Click **Commit changes to main**

The Space will start building. **First build takes 4–6 minutes** because it downloads the 12MB PDF, builds the FAISS index, and loads FLAN-T5 (~250 MB). Watch the **Logs** tab.

### 2d. Verify it works
Once the build finishes, the App tab shows your live chatbot. Test it with: *"What are the symptoms of malaria?"* — you should get a real answer pulled from the PDF, with retrieval metadata.

✓ Your Space URL is `https://huggingface.co/spaces/YOUR-HF-USERNAME/medirag-medical-chatbot`. **Save this URL.**

---

## STEP 3 — Deploy the website to Netlify  (3 min)

Before deploying, replace the two placeholder URLs in the HTML.

### 3a. Update the URLs
Open `medirag-repo/website/index.html` in any text editor and find/replace:

| Find | Replace with |
|---|---|
| `HF_SPACE_URL_PLACEHOLDER` | your HF Space URL from Step 2d |
| `GITHUB_URL_PLACEHOLDER`   | your GitHub URL from Step 1c |

Save the file. **Both placeholders appear multiple times** — make sure your editor replaces all instances.

### 3b. Drag-drop deploy
1. Go to https://app.netlify.com/drop
2. Drag the entire `website` folder into the drop zone
3. Wait ~10 seconds — Netlify gives you a random URL like `https://elegant-fox-a3b4c5.netlify.app`
4. (Optional) Click **Site settings → Change site name** to set a custom one like `medirag-vitap`

✓ Your website is live at `https://your-chosen-name.netlify.app`.

### 3c. Push the URL changes back to GitHub
```bash
cd ~/Downloads/medirag-repo
git add website/index.html
git commit -m "chore: replace deployment URL placeholders"
git push
```

---

## Final URLs to record for your report

| Asset | URL |
|---|---|
| Source code (GitHub) | `https://github.com/YOUR-USERNAME/medical-chatbot-rag` |
| Live chatbot (HF Space) | `https://huggingface.co/spaces/YOUR-HF-USERNAME/medirag-medical-chatbot` |
| Project website (Netlify) | `https://YOUR-CHOSEN-NAME.netlify.app` |

Paste these into the project report on the title page and in the appendix.

---

## Troubleshooting

**"git push" rejected — authentication failed**
→ You used your GitHub password. Use the **PAT** instead (Step 1a).

**HF Space build fails with "Out of memory"**
→ This shouldn't happen on the free CPU tier with FLAN-T5-base. If it does, downgrade to `flan-t5-small` in `app.py` line 22: change `LLM_MODEL = "google/flan-t5-base"` to `"google/flan-t5-small"`.

**HF Space says "Building" for 10+ minutes**
→ Normal on first deploy. Check the Logs tab. The PDF download (~12 MB) and FAISS build are the slow steps.

**Website chatbot still says "I have a few sample answers cached"**
→ This is expected for queries not in the cached set. The cached chat on the Netlify page handles ~7 demo queries; everything else redirects to the live HF Space.

**Topic dropdown shows nothing in "Condition" field**
→ You must select a Body System first, OR scroll down in the Condition list (alphabetical entries appear after the system-specific ones).

---

## Optional: continuous deployment

If you want changes pushed to GitHub to auto-deploy:

- **Netlify:** Site settings → Build & deploy → Link site to Git → connect your `medical-chatbot-rag` repo, base directory = `website/`
- **HF Space:** Settings → Linked repository → enter your GitHub repo URL with subdirectory = `hf_space`

This is optional. The drag-drop / web upload methods above work fine for a one-shot deploy.
