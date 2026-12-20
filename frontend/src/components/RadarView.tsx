import React, { useEffect, useState } from "react";
import { ArrowUpRight, Clock, ExternalLink, Flame, ShieldAlert, TrendingDown, TrendingUp } from "lucide-react";
import { api, RadarSignal } from "../api";

interface Props {
  refreshTick: number;
  onTradeExecuted: () => void;
}

export const RadarView: React.FC<Props> = ({ refreshTick, onTradeExecuted }) => {
  const [signals, setSignals] = useState<RadarSignal[]>([]);
  const [loading, setLoading] = useState(true);
  const [tradingId, setTradingId] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    api
      .radar()
      .then((res) => setSignals(res.signals))
      .catch(() => {})
      .finally(() => setLoading(false));
  }, [refreshTick]);

  const executePaperTrade = async (sig: RadarSignal) => {
    setTradingId(sig.signal_id);
    setToast(null);
    try {
      const res = await api.openTrade({
        ticker: sig.ticker,
        direction: sig.direction,
        notional_inr: 20000,
        signal_id: sig.signal_id,
      });
      setToast(`Opened paper ${res.direction} on ${res.ticker} (₹20,000 @ ${res.entry_price})`);
      onTradeExecuted();
    } catch (e: any) {
      setToast(`Trade failed: ${e.message}`);
    } finally {
      setTradingId(null);
    }
  };

  if (loading) {
    return (
      <div className="grid gap-6 md:grid-cols-2">
        {[1, 2, 3, 4].map((n) => (
          <div key={n} className="spatial-card h-80 animate-pulse rounded-3xl p-6" />
        ))}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-[#4F46E5]">
            <Flame className="h-3.5 w-3.5" />
            Top Weird Setups — News-vs-Price Divergence
          </span>
          <h2 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">
            Daily Anomaly Radar
          </h2>
          <p className="mt-1 text-sm text-slate-500">
            Ranked liquid proxies where regional supply-shock news diverges from flat 48-hour price action.
          </p>
        </div>
        {toast && (
          <div className="rounded-2xl border border-teal-200 bg-teal-50 px-4 py-2 text-sm font-medium text-teal-900">
            {toast}
          </div>
        )}
      </div>

      {signals.length === 0 ? (
        <div className="spatial-card rounded-3xl p-12 text-center">
          <p className="text-base font-medium text-slate-700">No anomaly setups scanned yet.</p>
          <p className="mt-1 text-sm text-slate-500">
            Click <strong>Run Radar Scan</strong> in the top bar to evaluate today&apos;s news clusters.
          </p>
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          {signals.map((sig) => {
            const isLong = sig.direction === "LONG";
            return (
              <article
                key={sig.signal_id}
                className="spatial-card flex flex-col justify-between rounded-3xl p-6 transition hover:border-indigo-200"
              >
                <div>
                  {/* Header Row */}
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-xl font-bold tracking-tight text-slate-900">
                          {sig.ticker}
                        </span>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                            isLong
                              ? "bg-[#00C7B1]/15 text-teal-800"
                              : "bg-rose-100 text-rose-800"
                          }`}
                        >
                          {isLong ? <TrendingUp className="h-3.5 w-3.5" /> : <TrendingDown className="h-3.5 w-3.5" />}
                          {sig.direction}
                        </span>
                        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600 tabular-nums">
                          L1 #{sig.l1_code}
                        </span>
                      </div>
                      <p className="mt-0.5 text-sm text-slate-500">{sig.asset_name}</p>
                    </div>

                    {/* Novelty & Divergence Metrics */}
                    <div className="flex gap-3 text-right">
                      <div className="rounded-2xl bg-indigo-50/80 px-3 py-2">
                        <div className="text-[11px] font-medium uppercase tracking-wider text-indigo-700">
                          Novelty
                        </div>
                        <div className="text-lg font-bold text-[#4F46E5] tabular-nums">
                          {sig.novelty_score.toFixed(1)}
                        </div>
                      </div>
                      <div className="rounded-2xl bg-teal-50/80 px-3 py-2">
                        <div className="text-[11px] font-medium uppercase tracking-wider text-teal-800">
                          Divergence
                        </div>
                        <div className="text-lg font-bold text-[#00A896] tabular-nums">
                          {sig.divergence_score.toFixed(0)}%
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* 3-Part Trade Dossier */}
                  <div className="mt-5 space-y-4">
                    {/* 1. HOW */}
                    <div className="rounded-2xl bg-slate-50/90 p-4">
                      <div className="text-xs font-bold uppercase tracking-wider text-[#4F46E5]">
                        1. HOW — Causal Supply-Chain Mechanism
                      </div>
                      <ol className="mt-2 space-y-1.5 text-sm text-slate-700">
                        <li><span className="font-semibold text-slate-900">Step 1:</span> {sig.dossier.how.step_1}</li>
                        <li><span className="font-semibold text-slate-900">Step 2:</span> {sig.dossier.how.step_2}</li>
                        <li><span className="font-semibold text-slate-900">Step 3:</span> {sig.dossier.how.step_3}</li>
                      </ol>
                    </div>

                    {/* 2. WHEN */}
                    <div className="flex items-start gap-3 rounded-2xl border border-slate-200/80 bg-white p-4">
                      <Clock className="mt-0.5 h-5 w-5 shrink-0 text-[#00C7B1]" />
                      <div>
                        <div className="text-xs font-bold uppercase tracking-wider text-slate-500">
                          2. WHEN — Empirical DuckDB Analog Lag Window
                        </div>
                        <p className="mt-0.5 text-sm font-semibold text-slate-900">
                          {sig.dossier.when.lag_window}
                        </p>
                        <p className="mt-0.5 text-xs text-slate-500">{sig.dossier.when.analog_summary}</p>
                      </div>
                    </div>

                    {/* 3. HOW TO BET */}
                    <div className="rounded-2xl border border-indigo-100 bg-indigo-50/40 p-4">
                      <div className="text-xs font-bold uppercase tracking-wider text-[#4F46E5]">
                        3. HOW TO BET — Liquid Proxy &amp; Risk Rules
                      </div>
                      <p className="mt-1 text-sm text-slate-800">{sig.dossier.how_to_bet.entry_rule}</p>
                      <p className="mt-1 text-xs text-slate-600">{sig.dossier.how_to_bet.invalidation_rule}</p>
                      <div className="mt-2 flex items-center gap-1.5 text-xs font-medium text-teal-800">
                        <ShieldAlert className="h-3.5 w-3.5" />
                        {sig.dossier.how_to_bet.liquidity_note}
                      </div>
                    </div>
                  </div>
                </div>

                {/* Footer: Source Verification & Paper Trade Action */}
                <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
                  <div className="flex flex-wrap gap-2">
                    {sig.sources.slice(0, 2).map((src, idx) => (
                      <a
                        key={idx}
                        href={src.url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-600 transition hover:border-[#4F46E5] hover:text-[#4F46E5]"
                      >
                        {src.region} Source
                        <ExternalLink className="h-3 w-3" />
                      </a>
                    ))}
                  </div>

                  <button
                    onClick={() => executePaperTrade(sig)}
                    disabled={tradingId === sig.signal_id}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#4F46E5] disabled:opacity-50"
                  >
                    {tradingId === sig.signal_id ? "Executing..." : "Paper Trade ₹20,000"}
                    <ArrowUpRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
};
