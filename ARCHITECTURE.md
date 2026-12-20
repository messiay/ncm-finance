# Multimodal Market NCM (Next-Concept Modeling) — System Architecture

## 1. Overview & Hardware Profile
This repository implements a local-first, end-to-end **Multimodal Market Next-Concept Modeling (NCM) Anomaly Radar & Paper-Trading System** adapted from Hazy Research's two-stage coarse-to-fine NCM paradigm (`https://github.com/HazyResearch/ncm`).

- **Target Hardware:** Windows laptop with NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM), Python 3.11 (`.venv`), Node 20+.
- **Storage:** Embedded **DuckDB** (`data/market_ncm.duckdb`). Raw HTML/text is discarded immediately after regex filtering, clustering, and 384-d vector compression.
- **Zero-Cost Data:** GDELT 2.0 Events/GKG, regional commodity/agri RSS feeds, `yfinance`, FRED direct CSV endpoints, and Stooq CSV fallback.

## 2. Directory Layout
```text
ncm finance/
├── ARCHITECTURE.md
├── requirements.txt
├── start.bat
├── checkpoints/                  # Saved RVQ & NCM PyTorch weights
├── data/
│   └── market_ncm.duckdb         # Embedded analytical & vector store
├── data_pipeline/
│   ├── universe.json             # Curated liquid proxy universe & liquidity rules
│   ├── schema.py                 # DuckDB table definitions & helpers
│   ├── embedder.py               # Local all-MiniLM-L6-v2 384-d encoder
│   ├── ingest_news.py            # GDELT 2.0 + RSS + CPU crisis regex pre-filter
│   └── ingest_markets.py         # yfinance + FRED CSV + Stooq + liquidity filter
├── models/
│   ├── rvq_tokenizer.py          # Stage 1: Multiscale RVQ (K=4, EMA + dead-code reset)
│   └── ncm_generator.py          # Stage 2: Coarse-to-Fine Transformer + Analog Search
├── training/
│   ├── prepare_dataset.py        # 7d/30d multimodal window builder & divergence labels
│   ├── train_rvq.py              # Stage 1 trainer (AMP, perplexity, dead-code health)
│   ├── train_ncm.py              # Stage 2 trainer (grad checkpointing, L1 recall, lag MAE)
│   └── backtest.py               # Walk-forward OOS simulator w/ costs & slippage
├── app/
│   ├── dossier_formatter.py      # Ollama (gemma3:4b/qwen2.5:3b) JSON formatter + fallback
│   ├── scanner.py                # Daily News-vs-Price Divergence radar scanner
│   ├── paper_broker.py           # ₹1,00,000 virtual capital paper-trading ledger
│   └── main.py                   # FastAPI REST API + APScheduler daily cron
├── frontend/                     # React + Vite + Tailwind Apple-inspired dashboard
└── tests/                        # Pytest unit & integration tests
```

## 3. Two-Stage Multimodal NCM Architecture

### Stage 1: Multiscale Residual VQ Tokenizer (`models/rvq_tokenizer.py`)
- **Inputs:** Synchronized rolling 7-day windows combining:
  1. Daily pooled 384-d news-shock embeddings + scalar shock intensity/tone (`B, 7, 387`).
  2. Normalized cross-asset quantitative features: daily returns, 20-day realized volatility, volume z-scores, and macro yield spreads (`B, 7, F_mkt`).
- **Multiscale Hierarchy (`K=4` codebooks, `V=256`, latent `D=128`):**
  - `Level 1` (len `1`): Coarse macro regime / supply-shock fingerprint.
  - `Level 2` (len `2`): Early-vs-late week regional/sector propagation.
  - `Level 3` (len `4`): Mid-week repricing lag structure.
  - `Level 4` (len `7`): Daily microstructure residual.
- **Anti-Collapse:** EMA codebook updates (`decay=0.99`), Laplace smoothing, and automatic dead-code expiration/reset so rare black-swan shocks maintain active representations.

### Stage 2: Coarse-to-Fine Concept Generator (`models/ncm_generator.py`)
- **Backbone:** Compact Pre-Norm Transformer (RMSNorm, RoPE, SwiGLU) with gradient checkpointing and FP16 AMP.
  - `laptop-4gb` preset: `d_model=512, n_layers=8, n_heads=8` (~25M params, ~1.5 GB VRAM).
  - `full-80m` preset: `d_model=768, n_layers=12, n_heads=12` (~85M params, ~3.4 GB VRAM).
- **Parallel-per-Level Decoding:** Conditioned on 30 days of historical concept hierarchies, predicts next 3-to-5-day target concepts `Level 1 -> Level 4` in 4 parallel passes.
- **Outputs:**
  - `anomaly_prob` and `novelty_score` (Level-1 NLL surprisal + cosine distance to normal manifold).
  - Empirical **Lead-Time Lag Window** via DuckDB `list_cosine_similarity` search over historical `concept_codes.l1_vector`.

## 4. Risk, Liquidity & Zero-Money Paper Trading
- **Liquidity Filter:** Assets must satisfy `avg_20d_volume >= min_avg_daily_volume` and `estimated_spread_bps <= max_estimated_spread_bps` before entering the radar.
- **LLM Role Restriction:** Local Ollama (`gemma3:4b` / `qwen2.5:3b`) is strictly a structured JSON text formatter for the 3-Part Trade Dossier (`HOW`, `WHEN`, `HOW TO BET`). All numerical metrics are computed deterministically in Python/PyTorch.
- **Paper Broker:** Starts at `₹1,00,000` virtual capital with persistent DuckDB ledger, mark-to-market PnL, win rate, Sharpe ratio, and max drawdown.
