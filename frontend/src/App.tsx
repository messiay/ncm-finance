import React, { useEffect, useState } from "react";
import { Activity, Brain, Compass, Cpu, Layers, RefreshCw, ShieldCheck, Swords, Wallet } from "lucide-react";
import { api, HealthResponse } from "./api";
import { RadarView } from "./components/RadarView";
import { ClusterExplorerView } from "./components/ClusterExplorerView";
import { PortfolioView } from "./components/PortfolioView";
import { AutonomousBrainView } from "./components/AutonomousBrainView";
import { ArenaView } from "./components/ArenaView";

type Tab = "arena" | "brain" | "radar" | "clusters" | "portfolio";

export default function App() {
  const [activeTab, setActiveTab] = useState<Tab>("arena");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [isStatic, setIsStatic] = useState(false);
  const [dayLabel, setDayLabel] = useState<string>("Day 1");
  const [scanning, setScanning] = useState(false);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    api.health().then(setHealth).catch(() => {});
    api
      .liveState()
      .then((res) => {
        setIsStatic(res.mode === "static");
        setDayLabel(`Day ${res.state.bot.day_number}`);
      })
      .catch(() => {});
  }, [refreshTick]);

  const handleRunScan = async () => {
    setScanning(true);
    try {
      await api.scan(true);
      setRefreshTick((t) => t + 1);
    } catch {
      // ignore in static hosted mode
    } finally {
      setScanning(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900">
      {/* Top Spatial Navigation Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/85 backdrop-blur-xl">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#4F46E5] text-white shadow-sm">
              <Compass className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-semibold tracking-tight text-slate-900">
                  Market NCM Autonomous Trader
                </h1>
                <span className="rounded-full bg-teal-100 px-2.5 py-0.5 text-[11px] font-bold text-teal-800">
                  {dayLabel} LIVE
                </span>
              </div>
              <p className="text-xs text-slate-500">
                24/7 Self-Learning Paper Trader · Indian NSE Rules, RSI &amp; Macro Shock Radar
              </p>
            </div>
          </div>

          {/* Segmented Spatial Tab Control */}
          <nav className="flex flex-wrap items-center rounded-2xl bg-slate-100 p-1">
            {[
              { id: "arena" as Tab, label: "Agent Arena (12)", icon: Swords },
              { id: "brain" as Tab, label: "Autonomous Brain", icon: Brain },
              { id: "radar" as Tab, label: "Daily Radar", icon: Activity },
              { id: "portfolio" as Tab, label: "Paper Portfolio", icon: Wallet },
              { id: "clusters" as Tab, label: "Concept Clusters", icon: Layers },
            ].map(({ id, label, icon: Icon }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  onClick={() => setActiveTab(id)}
                  className={`flex items-center gap-2 rounded-xl px-3.5 py-2 text-sm font-medium transition-all ${
                    active
                      ? "bg-white text-[#4F46E5] shadow-sm"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {label}
                </button>
              );
            })}
          </nav>

          {/* Status Pills & Scan Trigger */}
          <div className="flex items-center gap-2.5">
            {health && !isStatic && (
              <div className="hidden items-center gap-2 xl:flex">
                <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-700">
                  <Cpu className="h-3.5 w-3.5 text-[#00C7B1]" />
                  {health.cuda_available ? health.gpu_name.replace("NVIDIA GeForce ", "") : "Cloud CPU"}
                </span>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-700">
                  <ShieldCheck className="h-3.5 w-3.5 text-[#4F46E5]" />
                  {health.ollama.available ? `Ollama: ${health.ollama.model}` : "Deterministic JSON"}
                </span>
              </div>
            )}

            {isStatic ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-200 bg-teal-50 px-3 py-1.5 text-xs font-semibold text-teal-800">
                ● 24/7 Cloud Snapshot
              </span>
            ) : (
              <button
                onClick={handleRunScan}
                disabled={scanning}
                className="inline-flex items-center gap-2 rounded-xl bg-[#4F46E5] px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-700 disabled:opacity-60"
              >
                <RefreshCw className={`h-4 w-4 ${scanning ? "animate-spin" : ""}`} />
                {scanning ? "Scanning..." : "Run Radar Scan"}
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-6 py-8">
        {activeTab === "arena" && <ArenaView refreshTick={refreshTick} />}
        {activeTab === "brain" && (
          <AutonomousBrainView
            refreshTick={refreshTick}
            onCycleComplete={() => setRefreshTick((t) => t + 1)}
          />
        )}
        {activeTab === "radar" && (
          <RadarView
            refreshTick={refreshTick}
            onTradeExecuted={() => setRefreshTick((t) => t + 1)}
          />
        )}
        {activeTab === "clusters" && <ClusterExplorerView refreshTick={refreshTick} />}
        {activeTab === "portfolio" && <PortfolioView refreshTick={refreshTick} />}
      </main>
    </div>
  );
}
