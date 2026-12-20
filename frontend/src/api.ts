export interface HealthResponse {
  status: string;
  cuda_available: boolean;
  gpu_name: string;
  ollama: { available: boolean; model: string | null };
  checkpoints: { rvq: boolean; ncm: boolean };
  counts: {
    news_clusters: number;
    market_ohlcv: number;
    concept_codes: number;
    radar_signals: number;
  };
}

export interface TradeDossier {
  how: { summary: string; step_1: string; step_2: string; step_3: string };
  when: { lag_window: string; min_days: number; max_days: number; analog_summary: string };
  how_to_bet: {
    ticker: string;
    asset_name: string;
    direction: string;
    entry_rule: string;
    invalidation_rule: string;
    liquidity_note: string;
  };
}

export interface RadarSignal {
  signal_id: string;
  scan_date: string;
  ticker: string;
  asset_name: string;
  direction: "LONG" | "SHORT";
  novelty_score: number;
  anomaly_prob: number;
  divergence_score: number;
  lag_window_min: number;
  lag_window_max: number;
  dossier: TradeDossier;
  sources: { headline: string; url: string; date: string; region: string }[];
  l1_code: number;
  analogs: { date: string; l1_code: number; similarity: number; forward_5d_return: number; peak_lag_days: number }[];
  formatter_mode: string;
}

export interface ClusterPoint {
  date: string;
  l1_code: number;
  x: number;
  y: number;
  novelty_score: number;
  shock_severity: number;
  forward_5d_return_pct: number;
  peak_lag_days: number;
}

export interface PortfolioSummary {
  initial_capital_inr: number;
  equity_inr: number;
  cash_inr: number;
  unsettled_cash_inr?: number;
  deployed_inr?: number;
  unrealized_pnl_inr: number;
  realized_pnl_inr: number;
  total_fees_inr?: number;
  total_return_pct: number;
  drawdown_pct: number;
  win_rate_pct: number;
  sharpe_ratio: number;
  open_positions: any[];
  closed_trades: any[];
  equity_curve: { date: string; equity_inr: number; drawdown_pct: number }[];
}

export interface LiveState {
  generated_at_ist: string;
  bot: {
    genesis_date: string;
    day_number: number;
    total_cycles: number;
    total_taxes_paid_inr: number;
    unsettled_cash_inr: number;
    last_cycle_at: string | null;
    last_cycle_note: string;
    indian_market_open: boolean;
  };
  rules: any;
  portfolio: PortfolioSummary;
  learner: {
    num_samples_learned: number;
    accuracy_pct: number;
    mode: string;
    blend_empirical_pct: number;
    last_updated: string | null;
    feature_weights: { feature: string; label: string; weight: number }[];
    rsi_buckets: { bucket: string; trades: number; win_rate_pct: number; avg_net_ret_pct: number }[];
  };
  technicals: {
    ticker: string;
    name: string;
    asset_class: string;
    price: number;
    rsi_14: number;
    rsi_regime: string;
    macd_hist_norm: number;
    ema_trend: number;
    atr_pct: number;
    bb_pct_b: number;
    ret_1d_pct: number;
    ret_5d_pct: number;
    is_liquid: boolean;
  }[];
  signals: RadarSignal[];
}

const API_BASE = "/api";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return res.json();
}

let cachedStaticState: LiveState | null = null;
async function fetchStaticState(): Promise<LiveState> {
  if (cachedStaticState) return cachedStaticState;
  const res = await fetch(`./live_state.json?t=${Date.now()}`);
  if (!res.ok) throw new Error("No live_state.json snapshot found");
  cachedStaticState = await res.json();
  return cachedStaticState!;
}

export const api = {
  health: () => req<HealthResponse>("/health"),
  liveState: async (): Promise<{ state: LiveState; mode: "live" | "static" }> => {
    try {
      const state = await req<LiveState>("/live-state");
      return { state, mode: "live" };
    } catch {
      const state = await fetchStaticState();
      return { state, mode: "static" };
    }
  },
  runCycle: (refresh_data = true) =>
    req<any>("/bot/run-cycle", {
      method: "POST",
      body: JSON.stringify({ refresh_data, max_new_trades: 2 }),
    }),
  radar: async () => {
    try {
      return await req<{ signals: RadarSignal[]; count: number }>("/radar");
    } catch {
      const s = await fetchStaticState();
      return { signals: s.signals || [], count: (s.signals || []).length };
    }
  },
  scan: (refresh_data = true) =>
    req<{ signals: RadarSignal[]; count: number }>("/radar/scan", {
      method: "POST",
      body: JSON.stringify({ refresh_data, top_n: 6 }),
    }),
  clusters: () => req<{ points: ClusterPoint[]; unique_l1_codes: number; total_windows: number }>("/clusters"),
  analogs: (l1_code: number) => req<any>(`/clusters/${l1_code}/analogs`),
  portfolio: async () => {
    try {
      return await req<PortfolioSummary>("/portfolio");
    } catch {
      const s = await fetchStaticState();
      return s.portfolio;
    }
  },
  openTrade: (payload: {
    ticker: string;
    direction: string;
    notional_inr: number;
    signal_id?: string;
  }) => req<any>("/portfolio/trade", { method: "POST", body: JSON.stringify(payload) }),
  closeTrade: (trade_id: string) => req<any>(`/portfolio/close/${trade_id}`, { method: "POST" }),
  trainingMetrics: () => req<{ rvq: any[]; ncm: any[] }>("/training/metrics"),
  backtest: () => req<any>("/backtest"),
  arena: async (): Promise<{ data: any; mode: "live" | "static" }> => {
    try {
      const data = await req<any>("/arena");
      return { data, mode: "live" };
    } catch {
      const res = await fetch(`./arena_state.json?t=${Date.now()}`);
      if (!res.ok) throw new Error("No arena_state.json snapshot found");
      return { data: await res.json(), mode: "static" };
    }
  },
  runArenaCycle: () => req<any>("/arena/run-cycle", { method: "POST" }),
};
