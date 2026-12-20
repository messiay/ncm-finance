# Deploying Your 24/7 Autonomous Paper Trader Online (₹0 Free)

You have **two** ready-to-use cloud hosting options built directly into this repository:

---

## Option A (Recommended — ₹0 Forever, Zero Sleep, Persistent Day-1 Ledger): GitHub Actions + GitHub Pages

Your laptop can stay completely **OFF**. GitHub's cloud runs `python -m app.auto_trader` every weekday at **09:30 IST, 12:30 IST, and 15:45 IST**, applies all Indian NSE rules (STT, GST, Stamp Duty, SEBI, DP, T+1 settlement), updates the RSI self-learning brain, commits the updated DuckDB + `live_state.json`, and redeploys your public website automatically.

### Steps (takes ~5 minutes):
1. Create a **new GitHub repository** (e.g., `market-ncm-trader`).
2. From this folder (`c:\Users\arjun\OneDrive\Desktop\ncm finance`), run:
   ```powershell
   git init
   git add .
   git commit -m "Initial commit: 24/7 Autonomous Market NCM Trader"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/market-ncm-trader.git
   git push -u origin main
   ```
3. On GitHub, go to **Settings → Pages → Source** and choose **GitHub Actions**.
4. Go to **Settings → Actions → General → Workflow permissions** and select **Read and write permissions**.
5. Go to **Actions → 24/7 Autonomous Paper Trader & Live Dashboard → Run workflow** to trigger your first live cloud run.
6. Your live 24/7 dashboard URL will appear at:
   `https://YOUR_USERNAME.github.io/market-ncm-trader/`

---

## Option B (Interactive Live FastAPI + Dashboard): Render / Railway / Fly.io (Docker)

If you also want live **"Run Auto-Trade Cycle"** and manual **"Paper Trade"** buttons directly on the public website:
1. Push this repo to GitHub (steps 1–2 above).
2. Go to [Render.com](https://render.com) → **New → Blueprint** → select your GitHub repo.
3. Render reads `render.yaml` + `Dockerfile` automatically and builds one single web service serving both FastAPI (`/api/*`) and the React dashboard (`/`).
4. *(Tip)* On Render's free tier, services sleep after 15 minutes of inactivity and disks reset on redeploy — so **Option A (GitHub Actions + Pages)** is strictly better for never losing your Day-1 ledger!
