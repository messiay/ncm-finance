import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, Award, Brain, Play, Swords, TrendingUp, Trophy } from "lucide-react";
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
  const podium = rows.slice(0, 3);

  const barData = rows.map((r) => ({
    name: r.name.replace(" (Champion)", "").replace(" Benchmark", ""),
    ret: r.total_return_pct,
    color: r.color,
  }));

  // Build synchronized Multi-Agent Equity Race series for top 5 + Buy & Hold
  const raceAgents = [
    ...rows.slice(0, 5),
    ...rows.filter((r) => r.id === "buy_and_hold" && !rows.slice(0, 5).some((x) => x.id === "buy_and_hold")),
  ];
  const allDates = Array.from(
    new Set(raceAgents.flatMap((ag) => (ag.equity_curve || []).map((pt: any) => pt.date)))
  ).sort();
  const raceData = allDates.map((d) => {
    const point: Record<string, any> = { date: d };
    for (const ag of raceAgents) {
      const match = (ag.equity_curve || []).find((pt: any) => pt.date === d);
      if (match) point[ag.id] = match.equity_inr;
    }
    return point;
  });

  // Merge recent open & closed trade activity across ALL 12 agents into a live feed
  const liveFeed: any[] = [];
  for (const ag of rows) {
    for (const c of (ag.closed_trades || []).slice(0, 3)) {
      liveFeed.push({
        agent: ag.name,
        color: ag.color,
        action: `CLOSED ${c.direction}`,
        ticker: c.ticker,
        date: c.exit_date || c.entry_date,
        detail: `${c.exit_reason || "EXIT"} · Fees ${fmtInr(c.total_fees_inr)}`,
        pnl: c.realized_pnl_inr,
      });
    }
    for (const p of (ag.open_positions || []).slice(0, 2)) {
      liveFeed.push({
        agent: ag.name,
        color: ag.color,
        action: `OPEN ${p.direction}`,
        ticker: p.ticker,
        date: p.entry_date,
        detail: `Entry ${p.entry_price} · RSI ${p.entry_rsi}`,
        pnl: p.unrealized_pnl_inr,
      });
    }
  }
  liveFeed.sort((a, b) => String(b.date).localeCompare(String(a.date)));

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-[#4F46E5]">
            <Swords className="h-3.5 w-3.5" />
            {arena.agent_count} Autonomous Agents Racing Live · ₹1,00,000 Each · Indian NSE Rules
          </span>
          <h2 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">
            Live Multi-Agent Trading Arena — Day {arena.day_number}
          </h2>
          <p className="mt-1 text-sm text-slate-500">
            All 12 strategies compete on identical live markets, pay real NSE STT/GST/Stamp/DP fees + T+1 settlement, and learn individually.
            Last sync: <strong>{arena.last_updated_ist}</strong> · Cycles: <strong>{arena.total_cycles}</strong>.
          </p>
        </div>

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

      {/* Top 3 Live Podium */}
      <div className="grid gap-4 md:grid-cols-3">
        {podium.map((ag, idx) => {
          const badge = idx === 0 ? "🥇 #1 LEADER" : idx === 1 ? "🥈 #2 CHALLENGER" : "🥉 #3 CONTENDER";
          const border =
            idx === 0
              ? "border-amber-300 bg-gradient-to-br from-amber-50/70 to-white"
              : idx === 1
              ? "border-slate-300 bg-white"
              : "border-orange-200 bg-white";
          return (
            <button
              key={ag.id}
              onClick={() => setSelectedId(ag.id)}
              className={`spatial-card rounded-3xl border p-5 text-left transition hover:-translate-y-0.5 ${border}`}
            >
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-bold tracking-wider text-slate-700">{badge}</span>
                <span
                  className="inline-flex h-3 w-3 rounded-full"
                  style={{ backgroundColor: ag.color }}
                />
              </div>
              <div className="mt-2 flex items-center gap-2">
                {idx === 0 && <Trophy className="h-5 w-5 text-amber-500" />}
                <span className="text-lg font-bold text-slate-900">{ag.name}</span>
              </div>
              <div className="text-xs text-slate-500">{ag.tag}</div>
              <div className="mt-4 flex items-baseline justify-between tabular-nums">
                <span className="text-2xl font-bold text-slate-900">{fmtInr(ag.equity_inr)}</span>
                <span
                  className={`text-sm font-bold ${
                    ag.total_return_pct >= 0 ? "text-teal-700" : "text-rose-600"
                  }`}
                >
                  {ag.total_return_pct >= 0 ? "+" : ""}
                  {ag.total_return_pct.toFixed(2)}%
                </span>
              </div>
              <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500 tabular-nums">
                <span>Open: {ag.open_count} · Closed: {ag.closed_count}</span>
                <span>Fees: {fmtInr(ag.total_fees_inr)}</span>
              </div>
            </button>
          );
        })}
      </div>

      {/* Dual Charts: Equity Race + Net Return Leaderboard Bar */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="spatial-card rounded-3xl p-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
              <TrendingUp className="h-4 w-4 text-[#00C7B1]" />
              Equity Race (Top 5 vs Benchmark)
            </div>
            <span className="text-xs text-slate-500 tabular-nums">Start ₹1,00,000</span>
          </div>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={raceData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="date" stroke="#64748B" fontSize={10} />
                <YAxis stroke="#64748B" fontSize={10} domain={["auto", "auto"]} />
                <ReferenceLine y={100000} stroke="#94A3B8" strokeDasharray="4 4" />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                {raceAgents.map((ag) => (
                  <Line
                    key={ag.id}
                    type="monotone"
                    dataKey={ag.id}
                    name={ag.name.replace(" (Champion)", "").replace(" Benchmark", "")}
                    stroke={ag.color}
                    strokeWidth={ag.id === "buy_and_hold" ? 2 : 2.5}
                    strokeDasharray={ag.id === "buy_and_hold" ? "5 4" : undefined}
                    dot={{ r: 3 }}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="spatial-card rounded-3xl p-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
              <Award className="h-4 w-4 text-[#4F46E5]" />
              All 12 Agents — Net Return After Indian Fees
            </div>
            <span className="text-xs text-slate-500 tabular-nums">
              B&amp;H: {arena.benchmark_return_pct >= 0 ? "+" : ""}
              {arena.benchmark_return_pct}%
            </span>
          </div>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} margin={{ top: 8, right: 12, left: 0, bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="name" stroke="#64748B" fontSize={9.5} angle={-22} textAnchor="end" interval={0} height={60} />
                <YAxis stroke="#64748B" fontSize={10} unit="%" />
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
      </div>

      {/* Live Multi-Agent Trade Feed + Leaderboard */}
      <div className="grid gap-6 lg:grid-cols-3">
        <div className="spatial-card rounded-3xl p-6 lg:col-span-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <Award className="h-4 w-4 text-[#4F46E5]" />
            Full 12-Agent Standings (Click Any Row to Inspect)
          </div>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="pb-2">#</th>
                  <th className="pb-2">Agent</th>
                  <th className="pb-2 text-right">Equity</th>
                  <th className="pb-2 text-right">Return</th>
                  <th className="pb-2 text-right">vs B&amp;H</th>
                  <th className="pb-2 text-right">Win%</th>
                  <th className="pb-2 text-right">Fees</th>
                  <th className="pb-2 text-right">O / C</th>
                  <th className="pb-2 text-right">Learn</th>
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
                      <td className="py-2 font-bold text-slate-900">
                        {r.rank === 1 ? "🥇" : r.rank === 2 ? "🥈" : r.rank === 3 ? "🥉" : `#${r.rank}`}
                      </td>
                      <td className="py-2">
                        <div className="font-semibold text-slate-900">
                          <span
                            className="mr-1.5 inline-block h-2 w-2 rounded-full"
                            style={{ backgroundColor: r.color }}
                          />
                          {r.name}
                        </div>
                        <div className="text-[10px] text-slate-500">{r.tag}</div>
                      </td>
                      <td className="py-2 text-right font-semibold">{fmtInr(r.equity_inr)}</td>
                      <td
                        className={`py-2 text-right font-bold ${
                          r.total_return_pct >= 0 ? "text-teal-700" : "text-rose-600"
                        }`}
                      >
                        {r.total_return_pct >= 0 ? "+" : ""}
                        {r.total_return_pct.toFixed(2)}%
                      </td>
                      <td
                        className={`py-2 text-right font-semibold ${
                          r.vs_benchmark_pct >= 0 ? "text-teal-700" : "text-rose-600"
                        }`}
                      >
                        {r.vs_benchmark_pct >= 0 ? "+" : ""}
                        {r.vs_benchmark_pct.toFixed(2)}%
                      </td>
                      <td className="py-2 text-right">{r.win_rate_pct.toFixed(0)}%</td>
                      <td className="py-2 text-right text-rose-600">{fmtInr(r.total_fees_inr)}</td>
                      <td className="py-2 text-right">
                        {r.open_count}/{r.closed_count}
                      </td>
                      <td className="py-2 text-right font-semibold text-[#4F46E5]">{r.learned_count}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Live Competition Feed */}
        <div className="spatial-card rounded-3xl p-6">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <Activity className="h-4 w-4 text-[#00C7B1]" />
            Live Arena Trade Feed
          </div>
          <div className="mt-4 max-h-96 space-y-2.5 overflow-y-auto pr-1">
            {liveFeed.slice(0, 18).map((ev, i) => (
              <div
                key={i}
                className="rounded-2xl border border-slate-100 bg-slate-50/80 p-3 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-slate-900">
                    <span
                      className="mr-1.5 inline-block h-2 w-2 rounded-full"
                      style={{ backgroundColor: ev.color }}
                    />
                    {ev.agent.replace(" (Champion)", "")}
                  </span>
                  <span className="text-[10px] text-slate-400">{ev.date}</span>
                </div>
                <div className="mt-1 flex items-center justify-between tabular-nums">
                  <span className="font-medium text-slate-700">
                    {ev.action} <strong>{ev.ticker}</strong>
                  </span>
                  <span
                    className={`font-bold ${
                      ev.pnl >= 0 ? "text-teal-700" : "text-rose-600"
                    }`}
                  >
                    {ev.pnl >= 0 ? "+" : ""}
                    {fmtInr(ev.pnl)}
                  </span>
                </div>
                <div className="mt-0.5 text-[10px] text-slate-500">{ev.detail}</div>
              </div>
            ))}
          </div>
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
              {selected.name} — Learned Feature Weights ({selected.learned_count} trades)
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
