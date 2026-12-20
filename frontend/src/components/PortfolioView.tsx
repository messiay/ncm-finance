import React, { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, CheckCircle2, TrendingUp, Wallet } from "lucide-react";
import { api, PortfolioSummary } from "../api";

export const PortfolioView: React.FC<{ refreshTick: number }> = ({ refreshTick }) => {
  const [portfolio, setPortfolio] = useState<PortfolioSummary | null>(null);
  const [backtest, setBacktest] = useState<any>(null);
  const [metrics, setMetrics] = useState<{ rvq: any[]; ncm: any[] }>({ rvq: [], ncm: [] });
  const [closingId, setClosingId] = useState<string | null>(null);

  const loadAll = () => {
    api.portfolio().then(setPortfolio).catch(() => {});
    api.backtest().then(setBacktest).catch(() => {});
    api.trainingMetrics().then(setMetrics).catch(() => {});
  };

  useEffect(() => {
    loadAll();
  }, [refreshTick]);

  const handleClose = async (tradeId: string) => {
    setClosingId(tradeId);
    try {
      await api.closeTrade(tradeId);
      loadAll();
    } finally {
      setClosingId(null);
    }
  };

  const fmtInr = (v: number) =>
    `₹${v.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

  return (
    <div className="space-y-6">
      <div>
        <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-[#4F46E5]">
          <Wallet className="h-3.5 w-3.5" />
          ₹0 Paper-Trading Engine &amp; Model Health Monitor
        </span>
        <h2 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">
          Paper Portfolio &amp; Backtest Tracker
        </h2>
      </div>

      {/* KPI Strip */}
      {portfolio && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="spatial-card rounded-3xl p-5">
            <div className="text-xs font-medium text-slate-500">Virtual Equity (Start ₹1,00,000)</div>
            <div className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">
              {fmtInr(portfolio.equity_inr)}
            </div>
            <div
              className={`mt-1 text-xs font-semibold tabular-nums ${
                portfolio.total_return_pct >= 0 ? "text-[#00A896]" : "text-rose-600"
              }`}
            >
              {portfolio.total_return_pct >= 0 ? "+" : ""}
              {portfolio.total_return_pct.toFixed(2)}% total return
            </div>
          </div>

          <div className="spatial-card rounded-3xl p-5">
            <div className="text-xs font-medium text-slate-500">Available Cash</div>
            <div className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">
              {fmtInr(portfolio.cash_inr)}
            </div>
            <div className="mt-1 text-xs text-slate-500 tabular-nums">
              Unrealized: {fmtInr(portfolio.unrealized_pnl_inr)}
            </div>
          </div>

          <div className="spatial-card rounded-3xl p-5">
            <div className="text-xs font-medium text-slate-500">Paper Win Rate / Sharpe</div>
            <div className="mt-1 text-2xl font-bold text-[#4F46E5] tabular-nums">
              {portfolio.win_rate_pct.toFixed(1)}% · {portfolio.sharpe_ratio.toFixed(2)}
            </div>
            <div className="mt-1 text-xs text-slate-500 tabular-nums">
              Max Drawdown: {portfolio.drawdown_pct.toFixed(2)}%
            </div>
          </div>

          <div className="spatial-card rounded-3xl p-5">
            <div className="text-xs font-medium text-slate-500">OOS Backtest (Net of Costs)</div>
            <div className="mt-1 text-2xl font-bold text-[#00A896] tabular-nums">
              {backtest ? `${backtest.total_return_pct >= 0 ? "+" : ""}${backtest.total_return_pct}%` : "—"}
            </div>
            <div className="mt-1 text-xs text-slate-500 tabular-nums">
              {backtest
                ? `Sharpe ${backtest.sharpe_ratio} · ${backtest.num_trades} trades (${backtest.cost_bps_roundtrip} bps RT)`
                : "Run training/backtest.py"}
            </div>
          </div>
        </div>
      )}

      {/* Equity Curve + Open Positions */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="spatial-card rounded-3xl p-6">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <TrendingUp className="h-4 w-4 text-[#00C7B1]" />
            Simulated Equity Curve (OOS Backtest)
          </div>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={backtest?.equity_curve || portfolio?.equity_curve || []}>
                <defs>
                  <linearGradient id="tealGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#00C7B1" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#00C7B1" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="date" stroke="#64748B" fontSize={11} />
                <YAxis stroke="#64748B" fontSize={11} domain={["auto", "auto"]} />
                <Tooltip />
                <Area
                  type="monotone"
                  dataKey="equity_inr"
                  stroke="#00C7B1"
                  strokeWidth={2.5}
                  fill="url(#tealGrad)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="spatial-card rounded-3xl p-6">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <CheckCircle2 className="h-4 w-4 text-[#4F46E5]" />
            Open Paper Positions ({portfolio?.open_positions.length || 0})
          </div>
          <div className="mt-4 overflow-x-auto">
            {portfolio && portfolio.open_positions.length > 0 ? (
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-100 text-slate-500">
                    <th className="pb-2">Ticker</th>
                    <th className="pb-2">Side</th>
                    <th className="pb-2 text-right">Entry</th>
                    <th className="pb-2 text-right">Notional</th>
                    <th className="pb-2 text-right">MTM PnL</th>
                    <th className="pb-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {portfolio.open_positions.map((pos) => (
                    <tr key={pos.trade_id}>
                      <td className="py-2.5 font-semibold text-slate-900">{pos.ticker}</td>
                      <td className="py-2.5">
                        <span className="rounded-full bg-indigo-50 px-2 py-0.5 font-semibold text-[#4F46E5]">
                          {pos.direction}
                        </span>
                      </td>
                      <td className="py-2.5 text-right">{pos.entry_price}</td>
                      <td className="py-2.5 text-right">{fmtInr(pos.notional_inr)}</td>
                      <td
                        className={`py-2.5 text-right font-semibold ${
                          pos.unrealized_pnl_inr >= 0 ? "text-teal-700" : "text-rose-600"
                        }`}
                      >
                        {fmtInr(pos.unrealized_pnl_inr)}
                      </td>
                      <td className="py-2.5 text-right">
                        <button
                          onClick={() => handleClose(pos.trade_id)}
                          disabled={closingId === pos.trade_id}
                          className="rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-rose-300 hover:text-rose-700"
                        >
                          Close
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p className="py-12 text-center text-sm text-slate-500">
                No open positions. Click <strong>Paper Trade ₹20,000</strong> on any Daily Radar card.
              </p>
            )}
          </div>
        </div>
      </div>

      {/* Training Loss & Codebook Health Monitor */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="spatial-card rounded-3xl p-6">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <Activity className="h-4 w-4 text-[#4F46E5]" />
            Stage 1 RVQ Loss &amp; Codebook Perplexity
          </div>
          <div className="mt-4 h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={metrics.rvq}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="epoch" stroke="#64748B" fontSize={11} />
                <YAxis yAxisId="left" stroke="#4F46E5" fontSize={11} />
                <YAxis yAxisId="right" orientation="right" stroke="#00C7B1" fontSize={11} />
                <Tooltip />
                <Line yAxisId="left" type="monotone" dataKey="val_loss" name="Val Loss" stroke="#4F46E5" strokeWidth={2} />
                <Line yAxisId="right" type="monotone" dataKey="codebook_perplexity" name="Perplexity" stroke="#00C7B1" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="spatial-card rounded-3xl p-6">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <Activity className="h-4 w-4 text-[#00C7B1]" />
            Stage 2 NCM Transformer Loss &amp; Lead-Time MAE
          </div>
          <div className="mt-4 h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={metrics.ncm}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="epoch" stroke="#64748B" fontSize={11} />
                <YAxis yAxisId="left" stroke="#4F46E5" fontSize={11} />
                <YAxis yAxisId="right" orientation="right" stroke="#00C7B1" fontSize={11} />
                <Tooltip />
                <Line yAxisId="left" type="monotone" dataKey="val_loss" name="Val Loss" stroke="#4F46E5" strokeWidth={2} />
                <Line yAxisId="right" type="monotone" dataKey="lead_time_mae" name="Lag MAE (d)" stroke="#00C7B1" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
