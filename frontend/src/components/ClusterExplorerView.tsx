import React, { useEffect, useState } from "react";
import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { Layers, Sparkles } from "lucide-react";
import { api, ClusterPoint } from "../api";

export const ClusterExplorerView: React.FC<{ refreshTick: number }> = ({ refreshTick }) => {
  const [points, setPoints] = useState<ClusterPoint[]>([]);
  const [stats, setStats] = useState({ unique_l1_codes: 0, total_windows: 0 });
  const [selected, setSelected] = useState<ClusterPoint | null>(null);
  const [analogs, setAnalogs] = useState<any>(null);

  useEffect(() => {
    api
      .clusters()
      .then((res) => {
        setPoints(res.points);
        setStats({ unique_l1_codes: res.unique_l1_codes, total_windows: res.total_windows });
        if (res.points.length > 0 && !selected) {
          const latest = res.points[res.points.length - 1];
          setSelected(latest);
          api.analogs(latest.l1_code).then(setAnalogs).catch(() => {});
        }
      })
      .catch(() => {});
  }, [refreshTick]);

  const handleSelect = (pt: ClusterPoint) => {
    setSelected(pt);
    api.analogs(pt.l1_code).then(setAnalogs).catch(() => {});
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-teal-50 px-3 py-1 text-xs font-semibold text-teal-800">
            <Layers className="h-3.5 w-3.5" />
            Stage 1 RVQ Latent Manifold (Level-1 Coarse Macro Regimes)
          </span>
          <h2 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">
            Concept Cluster Explorer
          </h2>
          <p className="mt-1 text-sm text-slate-500">
            Click any 7-day window point to inspect its Level-1 macro shock fingerprint and nearest DuckDB historical analogs.
          </p>
        </div>

        <div className="flex gap-3">
          <div className="spatial-card rounded-2xl px-4 py-2.5">
            <div className="text-xs text-slate-500">Active L1 Codes</div>
            <div className="text-xl font-bold text-[#4F46E5] tabular-nums">{stats.unique_l1_codes}</div>
          </div>
          <div className="spatial-card rounded-2xl px-4 py-2.5">
            <div className="text-xs text-slate-500">Encoded Windows</div>
            <div className="text-xl font-bold text-slate-900 tabular-nums">{stats.total_windows}</div>
          </div>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        {/* 2D PCA Concept Map */}
        <div className="spatial-card rounded-3xl p-6 lg:col-span-2">
          <h3 className="text-sm font-semibold text-slate-800">
            Level-1 Macro Shock Projection (PCA-2D)
          </h3>
          <div className="mt-4 h-96 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 16, right: 16, bottom: 16, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" dataKey="x" name="PC1" stroke="#64748B" fontSize={12} />
                <YAxis type="number" dataKey="y" name="PC2" stroke="#64748B" fontSize={12} />
                <ZAxis type="number" dataKey="novelty_score" range={[60, 260]} name="Novelty" />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3" }}
                  content={({ payload }) => {
                    if (!payload || !payload.length) return null;
                    const p: ClusterPoint = payload[0].payload;
                    return (
                      <div className="rounded-2xl border border-slate-200 bg-white p-3 text-xs shadow-lg">
                        <div className="font-bold text-slate-900">
                          {p.date} — L1 Code #{p.l1_code}
                        </div>
                        <div className="mt-1 text-slate-600 tabular-nums">
                          Novelty: <strong>{p.novelty_score}</strong> | 5d Ret:{" "}
                          <strong>{p.forward_5d_return_pct}%</strong> | Lag: <strong>{p.peak_lag_days}d</strong>
                        </div>
                      </div>
                    );
                  }}
                />
                <Scatter
                  name="Macro Windows"
                  data={points}
                  fill="#4F46E5"
                  fillOpacity={0.78}
                  onClick={(e: any) => e?.payload && handleSelect(e.payload)}
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Analog Inspector Panel */}
        <div className="spatial-card rounded-3xl p-6">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <Sparkles className="h-4 w-4 text-[#00C7B1]" />
            Historical Analog Matches
          </div>

          {selected ? (
            <div className="mt-4 space-y-4">
              <div className="rounded-2xl bg-indigo-50/70 p-4">
                <div className="text-xs font-semibold uppercase tracking-wider text-[#4F46E5]">
                  Selected Window
                </div>
                <div className="mt-1 text-lg font-bold text-slate-900 tabular-nums">
                  L1 Concept #{selected.l1_code}
                </div>
                <div className="mt-1 text-xs text-slate-600">
                  Date: {selected.date} · Novelty {selected.novelty_score} · Peak Lag {selected.peak_lag_days}d
                </div>
              </div>

              {analogs && (
                <>
                  <div className="flex items-center justify-between rounded-2xl border border-slate-200 p-3 text-xs">
                    <span className="text-slate-500">Empirical Lag Window</span>
                    <span className="font-bold text-teal-700 tabular-nums">
                      {analogs.lag_window_min}–{analogs.lag_window_max} trading days
                    </span>
                  </div>

                  <div className="space-y-2">
                    {(analogs.analogs || []).map((a: any, i: number) => (
                      <div
                        key={i}
                        className="flex items-center justify-between rounded-xl border border-slate-100 bg-slate-50/70 px-3 py-2 text-xs"
                      >
                        <div>
                          <div className="font-semibold text-slate-800">{a.date}</div>
                          <div className="text-slate-500">L1 #{a.l1_code} · Lag {a.peak_lag_days}d</div>
                        </div>
                        <div className="text-right tabular-nums">
                          <div className="font-semibold text-[#4F46E5]">
                            {(a.similarity * 100).toFixed(1)}% sim
                          </div>
                          <div className={a.forward_5d_return >= 0 ? "text-teal-700" : "text-rose-600"}>
                            {(a.forward_5d_return * 100).toFixed(2)}% 5d
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>
          ) : (
            <p className="mt-4 text-sm text-slate-500">
              Train the RVQ tokenizer to populate Level-1 concept vectors.
            </p>
          )}
        </div>
      </div>
    </div>
  );
};
