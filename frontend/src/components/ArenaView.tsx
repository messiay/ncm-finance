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
import { Award, Brain, Play, Swords, TrendingUp, Trophy } from "lucide-react";
import { api } from "../api";

export const ArenaView: React.FC<{ refreshTick: number }> = ({ refreshTick }) => {
  const [arena, setArena] = useState<any>(null);
  const [mode, setMode] = useState<"live" | "static">("static");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  const load = () => {
    api
      .arena()
      .then((res) => {
        setArena(res.data);
        setMode(res.mode);
        if (!selectedId && res.data?.leaderboard?.length > 0) {
          setSelectedId(res.data.leaderboard[0].id);
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    load();
  }, [refreshTick]);

  const handleRun = async () => {
    setRunning(true);
    try {
      const updated = await api.runArenaCycle();
      setArena(updated);
    } finally {
      setRunning(false);
    }
  };

  const fmtInr = (v: number) =>
    `₹${(v || 0).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

  if (!arena) {
    return <div className="spatial-card h-72 animate-pulse rounded-3xl p-8" />;
  }

  const rows: any[] = arena.leaderboard || [];
  const selected = rows.find((r) => r.id === selectedId) || rows[0];
  const champ = rows[0];

  const barData = rows.map((r) => ({
    name: r.name.replace(" (Champion)", "").replace(" Benchmark", ""),
    ret: r.total_return_pct,
    color: r.color,
  }));

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-[#4F46E5]">
            <Swords className="h-3.5 w-3.5" />
            {arena.agent_count} Autonomous Agents · Independent ₹1,00,000 Ledgers · Indian NSE Rules
          </span>
          <h2 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">
            Live Multi-Agent Trading Arena — Day {arena.day_number}
          </h2>
          <p className="mt-1 text-sm text-slate-500">
            Every agent trades the exact same live market &amp; news data, pays real NSE fees/STT/GST/DP + T+1 settlement, and learns from its own outcomes.
            Updated <strong>{arena.last_updated_ist}</strong>.
          </p>
        </div>

        <div className="flex items-center gap-3">
          {champ && (
            <div className="spatial-card flex items-center gap-2.5 rounded-2xl px-4 py-2.5">
              <Trophy className="h-5 w-5 text-amber-500" />
              <div className="text-xs">
                <div className="text-slate-500">Current #1 Leader</div>
                <div className="font-bold text-slate-900">
                  {champ.name} ({champ.total_return_pct >= 0 ? "+" : ""}
                  {champ.total_return_pct}%)
                </div>
              </div>
            </div>
          )}
          {mode === "live" && (
            <button
              onClick={handleRun}
              disabled={running}
              className="inline-flex items-center gap-2 rounded-xl bg-[#4F46E5] px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:opacity-60"
            >
              <Play className="h-4 w-4" />
              {running ? "Running 12 Agents..." : "Run Arena Cycle"}
            </button>
          )}
        </div>
      </div>

      {/* Return Comparison Bar Chart */}
      <div className="spatial-card rounded-3xl p-6">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <TrendingUp className="h-4 w-4 text-[#00C7B1]" />
            Net Return Comparison (After Indian STT, Brokerage, GST, Stamp Duty &amp; Slippage)
          </div>
          <span className="text-xs text-slate-500 tabular-nums">
            Benchmark: {arena.benchmark_return_pct >= 0 ? "+" : ""}
            {arena.benchmark_return_pct}%
          </span>
        </div>
        <div className="mt-4 h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={barData} margin={{ top: 8, right: 16, left: 0, bottom: 24 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis dataKey="name" stroke="#64748B" fontSize={10} angle={-18} textAnchor="end" interval={0} height={54} />
              <YAxis stroke="#64748B" fontSize={11} unit="%" />
              <ReferenceLine y={0} stroke="#94A3B8" />
              <Tooltip />
              <Bar dataKey="ret" name="Return %" radius={[6, 6, 0, 0]}>
                {barData.map((entry, idx) => (
                  <Cell key={idx} fill={entry.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Leaderboard Table */}
      <div className="spatial-card rounded-3xl p-6">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
          <Award className="h-4 w-4 text-[#4F46E5]" />
          Live Leaderboard (Click Any Agent to Inspect Its Positions &amp; Learned Brain)
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="pb-2.5">Rank</th>
                <th className="pb-2.5">Agent</th>
                <th className="pb-2.5">Strategy</th>
                <th className="pb-2.5 text-right">Equity</th>
                <th className="pb-2.5 text-right">Return</th>
                <th className="pb-2.5 text-right">vs B&amp;H</th>
                <th className="pb-2.5 text-right">Win Rate</th>
                <th className="pb-2.5 text-right">Sharpe</th>
                <th className="pb-2.5 text-right">Max DD</th>
                <th className="pb-2.5 text-right">Taxes/Fees</th>
                <th className="pb-2.5 text-right">Open/Closed</th>
                <th className="pb-2.5 text-right">Learned</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {rows.map((r) => {
                const isSel = selected?.id === r.id;
                return (
                  <tr
                    key={r.id}
                    onClick={() => setSelectedId(r.id)}
                    className={`cursor-pointer transition ${
                      isSel ? "bg-indigo-50/70" : "hover:bg-slate-50"
                    }`}
                  >
                    <td className="py-2.5 font-bold text-slate-900">
                      {r.rank === 1 ? "🥇 #1" : r.rank === 2 ? "🥈 #2" : r.rank === 3 ? "🥉 #3" : `#${r.rank}`}
                    </td>
                    <td className="py-2.5 font-semibold text-slate-900">
                      <span
                        className="mr-2 inline-block h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: r.color }}
                      />
                      {r.name}
                    </td>
                    <td className="py-2.5 text-slate-500">{r.tag}</td>
                    <td className="py-2.5 text-right font-semibold">{fmtInr(r.equity_inr)}</td>
                    <td
                      className={`py-2.5 text-right font-bold ${
                        r.total_return_pct >= 0 ? "text-teal-700" : "text-rose-600"
                      }`}
                    >
                      {r.total_return_pct >= 0 ? "+" : ""}
                      {r.total_return_pct.toFixed(2)}%
                    </td>
                    <td
                      className={`py-2.5 text-right font-semibold ${
                        r.vs_benchmark_pct >= 0 ? "text-teal-700" : "text-rose-600"
                      }`}
                    >
                      {r.vs_benchmark_pct >= 0 ? "+" : ""}
                      {r.vs_benchmark_pct.toFixed(2)}%
                    </td>
                    <td className="py-2.5 text-right">{r.win_rate_pct.toFixed(1)}%</td>
                    <td className="py-2.5 text-right">{r.sharpe_ratio.toFixed(2)}</td>
                    <td className="py-2.5 text-right">{r.max_drawdown_pct.toFixed(2)}%</td>
                    <td className="py-2.5 text-right text-rose-600">{fmtInr(r.total_fees_inr)}</td>
                    <td className="py-2.5 text-right">
                      {r.open_count} / {r.closed_count}
                    </td>
                    <td className="py-2.5 text-right font-semibold text-[#4F46E5]">{r.learned_count}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Selected Agent Deep Inspector */}
      {selected && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="spatial-card rounded-3xl p-6">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold text-slate-900">
                  #{selected.rank} {selected.name}
                </h3>
                <p className="text-xs text-slate-500">{selected.desc}</p>
              </div>
              <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-700 tabular-nums">
                Cash: {fmtInr(selected.cash_inr)}
              </span>
            </div>

            <div className="mt-4 overflow-x-auto">
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
                Open Positions ({selected.open_positions.length})
              </div>
              {selected.open_positions.length === 0 ? (
                <p className="py-6 text-center text-xs text-slate-500">No open positions right now.</p>
              ) : (
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-100 text-slate-500">
                      <th className="pb-1.5">Ticker</th>
                      <th className="pb-1.5">Side</th>
                      <th className="pb-1.5 text-right">Entry</th>
                      <th className="pb-1.5 text-right">SL / TP</th>
                      <th className="pb-1.5 text-right">RSI In→Now</th>
                      <th className="pb-1.5 text-right">MTM PnL</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 tabular-nums">
                    {selected.open_positions.map((p: any) => (
                      <tr key={p.trade_id}>
                        <td className="py-2 font-semibold text-slate-900">{p.ticker}</td>
                        <td className="py-2">{p.direction}</td>
                        <td className="py-2 text-right">{p.entry_price}</td>
                        <td className="py-2 text-right text-slate-500">
                          {p.stop_loss} / {p.target_price}
                        </td>
                        <td className="py-2 text-right">
                          {p.entry_rsi} → {p.current_rsi}
                        </td>
                        <td
                          className={`py-2 text-right font-bold ${
                            p.unrealized_pnl_inr >= 0 ? "text-teal-700" : "text-rose-600"
                          }`}
                        >
                          {fmtInr(p.unrealized_pnl_inr)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>

          <div className="spatial-card rounded-3xl p-6">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
              <Brain className="h-4 w-4 text-[#4F46E5]" />
              {selected.name} — Individual Learned Weights ({selected.learned_count} trades)
            </div>
            <div className="mt-4 h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={(selected.feature_weights || []).slice(0, 8)}
                  layout="vertical"
                  margin={{ left: 25 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis type="number" stroke="#64748B" fontSize={10} />
                  <YAxis type="category" dataKey="feature" stroke="#475569" fontSize={10} width={115} />
                  <ReferenceLine x={0} stroke="#94A3B8" />
                  <Tooltip />
                  <Bar dataKey="weight" name="Weight" radius={[0, 6, 6, 0]}>
                    {(selected.feature_weights || []).slice(0, 8).map((entry: any, idx: number) => (
                      <Cell key={idx} fill={entry.weight >= 0 ? "#4F46E5" : "#F43F5E"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
