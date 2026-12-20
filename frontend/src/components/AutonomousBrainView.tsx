import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Brain, CalendarClock, IndianRupee, Play, ShieldCheck, TrendingUp } from "lucide-react";
import { api, LiveState } from "../api";

export const AutonomousBrainView: React.FC<{
  refreshTick: number;
  onCycleComplete: () => void;
}> = ({ refreshTick, onCycleComplete }) => {
  const [liveState, setLiveState] = useState<LiveState | null>(null);
  const [mode, setMode] = useState<"live" | "static">("live");
  const [running, setRunning] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const load = () => {
    api
      .liveState()
      .then((res) => {
        setLiveState(res.state);
        setMode(res.mode);
      })
      .catch(() => {});
  };

  useEffect(() => {
    load();
  }, [refreshTick]);

  const handleRunCycle = async () => {
    setRunning(true);
    setToast(null);
    try {
      const res = await api.runCycle(true);
      setToast(`Day ${res.day_number}: ${res.cycle_note} — Equity ₹${res.equity_inr.toLocaleString("en-IN")}`);
      onCycleComplete();
      load();
    } catch (e: any) {
      setToast(`Run cycle unavailable in static mode (runs automatically on schedule).`);
    } finally {
      setRunning(false);
    }
  };

  const fmtInr = (v: number) =>
    `₹${(v || 0).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

  if (!liveState) {
    return <div className="spatial-card h-64 animate-pulse rounded-3xl p-8" />;
  }

  const { bot, rules, portfolio, learner, technicals } = liveState;

  return (
    <div className="space-y-6">
      {/* Header Row */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-teal-50 px-3 py-1 text-xs font-semibold text-teal-800">
            <Brain className="h-3.5 w-3.5" />
            24/7 Self-Learning Engine · Indian Market Rules (NSE/SEBI)
          </span>
          <h2 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">
            Day {bot.day_number} Autonomous Tracker &amp; RSI Brain
          </h2>
          <p className="mt-1 text-sm text-slate-500">
            Tracking since <strong>{bot.genesis_date}</strong> · Last updated{" "}
            <strong>{liveState.generated_at_ist}</strong> · Mode:{" "}
            <span className="font-semibold text-[#4F46E5]">
              {mode === "live" ? "Live Backend API" : "Static 24/7 Cloud Snapshot"}
            </span>
          </p>
        </div>

        <div className="flex items-center gap-3">
          {toast && (
            <div className="rounded-2xl border border-teal-200 bg-teal-50 px-4 py-2 text-xs font-medium text-teal-900">
              {toast}
            </div>
          )}
          {mode === "live" && (
            <button
              onClick={handleRunCycle}
              disabled={running}
              className="inline-flex items-center gap-2 rounded-xl bg-[#00C7B1] px-4 py-2 text-sm font-semibold text-slate-900 shadow-sm transition hover:bg-teal-400 disabled:opacity-60"
            >
              <Play className="h-4 w-4" />
              {running ? "Running Cycle..." : "Run Auto-Trade Cycle"}
            </button>
          )}
        </div>
      </div>

      {/* Day-1 Money Rules Strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <div className="spatial-card rounded-3xl p-5">
          <div className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
            <CalendarClock className="h-3.5 w-3.5 text-[#4F46E5]" />
            Day-1 Equity
          </div>
          <div className="mt-1 text-xl font-bold text-slate-900 tabular-nums">
            {fmtInr(portfolio.equity_inr)}
          </div>
          <div
            className={`mt-1 text-xs font-semibold tabular-nums ${
              portfolio.total_return_pct >= 0 ? "text-teal-700" : "text-rose-600"
            }`}
          >
            {portfolio.total_return_pct >= 0 ? "+" : ""}
            {portfolio.total_return_pct.toFixed(2)}% (Day {bot.day_number})
          </div>
        </div>

        <div className="spatial-card rounded-3xl p-5">
          <div className="text-xs font-medium text-slate-500">Settled Cash (Ready)</div>
          <div className="mt-1 text-xl font-bold text-slate-900 tabular-nums">
            {fmtInr(portfolio.cash_inr)}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            T+1 Unsettled: {fmtInr(bot.unsettled_cash_inr)}
          </div>
        </div>

        <div className="spatial-card rounded-3xl p-5">
          <div className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
            <IndianRupee className="h-3.5 w-3.5 text-rose-500" />
            Taxes, STT &amp; Fees Paid
          </div>
          <div className="mt-1 text-xl font-bold text-rose-600 tabular-nums">
            {fmtInr(bot.total_taxes_paid_inr)}
          </div>
          <div className="mt-1 text-xs text-slate-500">Brokerage + STT + GST + Stamp</div>
        </div>

        <div className="spatial-card rounded-3xl p-5">
          <div className="text-xs font-medium text-slate-500">Trades Learned</div>
          <div className="mt-1 text-xl font-bold text-[#4F46E5] tabular-nums">
            {learner.num_samples_learned}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            Empirical weight: {learner.blend_empirical_pct}%
          </div>
        </div>

        <div className="spatial-card rounded-3xl p-5">
          <div className="text-xs font-medium text-slate-500">NSE Market Status</div>
          <div className="mt-1 text-lg font-bold text-slate-900">
            {bot.indian_market_open ? (
              <span className="text-teal-600">● OPEN (IST)</span>
            ) : (
              <span className="text-slate-500">● CLOSED (IST)</span>
            )}
          </div>
          <div className="mt-1 text-xs text-slate-500">Cycles run: {bot.total_cycles}</div>
        </div>
      </div>

      {/* RSI Bucket Performance & Online Learner Weights */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="spatial-card rounded-3xl p-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
              <TrendingUp className="h-4 w-4 text-[#00C7B1]" />
              Win Rate by Entry RSI(14) Bucket
            </div>
            <span className="text-xs text-slate-500">{learner.mode}</span>
          </div>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={learner.rsi_buckets}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="bucket" stroke="#64748B" fontSize={10} />
                <YAxis stroke="#64748B" fontSize={11} unit="%" />
                <Tooltip />
                <Bar dataKey="win_rate_pct" name="Win Rate %" fill="#00C7B1" radius={[8, 8, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="spatial-card rounded-3xl p-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
              <Brain className="h-4 w-4 text-[#4F46E5]" />
              Online Learner Weights (What the Bot Values)
            </div>
            <span className="text-xs text-slate-500 tabular-nums">
              Acc: {learner.accuracy_pct}%
            </span>
          </div>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={learner.feature_weights.slice(0, 8)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" stroke="#64748B" fontSize={11} />
                <YAxis type="category" dataKey="label" stroke="#475569" fontSize={11} width={115} />
                <ReferenceLine x={0} stroke="#94A3B8" />
                <Tooltip />
                <Bar dataKey="weight" name="Weight" radius={[0, 6, 6, 0]}>
                  {learner.feature_weights.slice(0, 8).map((entry, idx) => (
                    <Cell key={idx} fill={entry.weight >= 0 ? "#4F46E5" : "#F43F5E"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Indian Money Rules Summary */}
      <div className="spatial-card rounded-3xl p-6">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
          <ShieldCheck className="h-4 w-4 text-[#4F46E5]" />
          Active Indian Money &amp; Risk Rules (Enforced Automatically on Every Trade)
        </div>
        <div className="mt-4 grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-2xl bg-slate-50 p-3">
            <div className="text-slate-500">Settlement &amp; Hours</div>
            <div className="mt-0.5 font-semibold text-slate-900">{rules?.settlement}</div>
            <div className="text-slate-500">{rules?.market_hours}</div>
          </div>
          <div className="rounded-2xl bg-slate-50 p-3">
            <div className="text-slate-500">NSE Statutory Charges</div>
            <div className="mt-0.5 font-semibold text-slate-900">STT: {rules?.charges?.stt_nse_cnc}</div>
            <div className="text-slate-500">Stamp: {rules?.charges?.stamp_duty_buy} · GST: 18%</div>
          </div>
          <div className="rounded-2xl bg-slate-50 p-3">
            <div className="text-slate-500">SEBI / Exchange / DP</div>
            <div className="mt-0.5 font-semibold text-slate-900">DP Sell: {rules?.charges?.dp_charge_sell}</div>
            <div className="text-slate-500">Exch: {rules?.charges?.exchange_txn_nse}</div>
          </div>
          <div className="rounded-2xl bg-slate-50 p-3">
            <div className="text-slate-500">Risk &amp; Shorting Rules</div>
            <div className="mt-0.5 font-semibold text-slate-900">
              Max {rules?.risk_limits?.max_position_pct}%/trade · {rules?.risk_limits?.max_open_positions} open
            </div>
            <div className="text-slate-500">CNC Delivery Shorting: Blocked</div>
          </div>
        </div>
      </div>

      {/* Live Asset RSI & Technical Scanner Table */}
      <div className="spatial-card rounded-3xl p-6">
        <h3 className="text-sm font-semibold text-slate-900">
          Live Technicals &amp; RSI(14) Scanner ({technicals.length} Assets)
        </h3>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="pb-2">Ticker</th>
                <th className="pb-2">Class</th>
                <th className="pb-2 text-right">Price</th>
                <th className="pb-2 text-right">RSI(14)</th>
                <th className="pb-2">RSI Regime</th>
                <th className="pb-2 text-right">MACD Hist</th>
                <th className="pb-2 text-right">EMA Trend</th>
                <th className="pb-2 text-right">ATR %</th>
                <th className="pb-2 text-right">5d Ret</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {technicals.map((t) => (
                <tr key={t.ticker}>
                  <td className="py-2 font-semibold text-slate-900">{t.ticker}</td>
                  <td className="py-2 text-slate-500">{t.asset_class}</td>
                  <td className="py-2 text-right">{t.price.toFixed(2)}</td>
                  <td
                    className={`py-2 text-right font-bold ${
                      t.rsi_14 < 35 ? "text-teal-700" : t.rsi_14 > 70 ? "text-rose-600" : "text-slate-800"
                    }`}
                  >
                    {t.rsi_14.toFixed(1)}
                  </td>
                  <td className="py-2">
                    <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700">
                      {t.rsi_regime}
                    </span>
                  </td>
                  <td className="py-2 text-right">{t.macd_hist_norm.toFixed(3)}</td>
                  <td className={`py-2 text-right font-semibold ${t.ema_trend >= 0 ? "text-teal-700" : "text-rose-600"}`}>
                    {t.ema_trend >= 0 ? "+" : ""}{t.ema_trend.toFixed(2)}
                  </td>
                  <td className="py-2 text-right">{t.atr_pct.toFixed(2)}%</td>
                  <td className={`py-2 text-right font-semibold ${t.ret_5d_pct >= 0 ? "text-teal-700" : "text-rose-600"}`}>
                    {t.ret_5d_pct >= 0 ? "+" : ""}{t.ret_5d_pct.toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Closed Trade Journal with Indian Fee Breakdown */}
      <div className="spatial-card rounded-3xl p-6">
        <h3 className="text-sm font-semibold text-slate-900">
          Closed Trade Journal ({portfolio.closed_trades.length})
        </h3>
        <div className="mt-4 overflow-x-auto">
          {portfolio.closed_trades.length === 0 ? (
            <p className="py-8 text-center text-sm text-slate-500">
              No closed trades yet — open trades close automatically on Stop-Loss, Target, RSI Reversal, or 10-day Max Hold.
            </p>
          ) : (
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="pb-2">Ticker</th>
                  <th className="pb-2">Side</th>
                  <th className="pb-2 text-right">Entry→Exit</th>
                  <th className="pb-2 text-right">RSI In→Out</th>
                  <th className="pb-2 text-right">Fees/STT</th>
                  <th className="pb-2 text-right">Net PnL</th>
                  <th className="pb-2">Exit Reason</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {portfolio.closed_trades.map((tr) => (
                  <tr key={tr.trade_id}>
                    <td className="py-2 font-semibold text-slate-900">{tr.ticker}</td>
                    <td className="py-2">{tr.direction}</td>
                    <td className="py-2 text-right">
                      {tr.entry_price} → {tr.exit_price}
                    </td>
                    <td className="py-2 text-right">
                      {tr.entry_rsi} → {tr.exit_rsi ?? "—"}
                    </td>
                    <td className="py-2 text-right text-rose-600">{fmtInr(tr.total_fees_inr)}</td>
                    <td
                      className={`py-2 text-right font-bold ${
                        tr.realized_pnl_inr >= 0 ? "text-teal-700" : "text-rose-600"
                      }`}
                    >
                      {fmtInr(tr.realized_pnl_inr)}
                    </td>
                    <td className="py-2 text-slate-500">{tr.exit_reason || "CLOSED"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
};
