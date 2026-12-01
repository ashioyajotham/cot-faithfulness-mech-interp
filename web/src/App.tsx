import React, { useEffect, useMemo, useState } from 'react';
import { AlertCircle, Loader2 } from 'lucide-react';
import { BenchmarkIndex, BenchmarkManifest } from './types/manifest';
import { Header, TabId } from './components/Header';
import { OverviewView } from './components/OverviewView';
import { LeaderboardView } from './components/LeaderboardView';
import { CircuitExplorerView } from './components/CircuitExplorerView';
import { TraceDebuggerView } from './components/TraceDebuggerView';
import { ForensicAuditView } from './components/ForensicAuditView';
import { ByorModal } from './components/ByorModal';

type TracesAuditSubTab = 'traces' | 'audit';

function getInitialTheme(): 'light' | 'dark' {
  try {
    const saved = localStorage.getItem('glasschain-theme');
    if (saved === 'dark') return 'dark';
  } catch {
    // Ignore storage access errors
  }
  return 'light';
}

export const App: React.FC = () => {
  const [indexData, setIndexData] = useState<BenchmarkIndex | null>(null);
  const [uploadedRuns, setUploadedRuns] = useState<BenchmarkManifest[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [theme, setTheme] = useState<'light' | 'dark'>(getInitialTheme);
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [tracesAuditSubTab, setTracesAuditSubTab] = useState<TracesAuditSubTab>('traces');
  const [selectedRunId, setSelectedRunId] = useState<string>('');
  const [byorOpen, setByorOpen] = useState(false);

  useEffect(() => {
    if (theme === 'dark') {
      document.documentElement.setAttribute('data-theme', 'dark');
    } else {
      document.documentElement.removeAttribute('data-theme');
    }
    try {
      localStorage.setItem('glasschain-theme', theme);
    } catch {
      // Ignore storage access errors
    }
  }, [theme]);

  useEffect(() => {
    let cancelled = false;
    const url = `${import.meta.env.BASE_URL}data/benchmark_index.json`;
    fetch(url)
      .then((res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} while loading ${url}`);
        }
        return res.json() as Promise<BenchmarkIndex>;
      })
      .then((data) => {
        if (cancelled) return;
        setIndexData(data);
        if (data.runs.length > 0) {
          setSelectedRunId(data.runs[0].provenance.run_id);
        }
        setLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : 'Failed to load benchmark_index.json');
        setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const allRuns = useMemo(() => {
    const base = indexData?.runs ?? [];
    const uploadedIds = new Set(uploadedRuns.map((r) => r.provenance.run_id));
    return [...uploadedRuns, ...base.filter((r) => !uploadedIds.has(r.provenance.run_id))];
  }, [indexData, uploadedRuns]);

  const handleAddByorRun = (manifest: BenchmarkManifest) => {
    setUploadedRuns((prev) => [
      manifest,
      ...prev.filter((r) => r.provenance.run_id !== manifest.provenance.run_id),
    ]);
    setSelectedRunId(manifest.provenance.run_id);
  };

  const handleRemoveByorRun = (runId: string) => {
    setUploadedRuns((prev) => prev.filter((r) => r.provenance.run_id !== runId));
    if (selectedRunId === runId && indexData?.runs[0]) {
      setSelectedRunId(indexData.runs[0].provenance.run_id);
    }
  };

  const navigateTop = () => {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleTabChange = (tab: TabId) => {
    setActiveTab(tab);
    navigateTop();
  };

  const handleInspectCircuits = (runId: string) => {
    setSelectedRunId(runId);
    setActiveTab('circuits');
    navigateTop();
  };

  const handleInspectTraces = (runId: string) => {
    setSelectedRunId(runId);
    setTracesAuditSubTab('traces');
    setActiveTab('traces_audit');
    navigateTop();
  };

  const handleOpenAudit = () => {
    setTracesAuditSubTab('audit');
    setActiveTab('traces_audit');
    navigateTop();
  };

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      <Header
        activeTab={activeTab}
        onTabChange={handleTabChange}
        uploadedCount={uploadedRuns.length}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        onOpenByor={() => setByorOpen(true)}
      />

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
        {loading && (
          <div className="flex flex-col items-center justify-center py-24 text-[var(--ink-muted)]">
            <Loader2 className="h-5 w-5 animate-spin text-[var(--faithful)]" />
            <p className="mt-3 text-sm font-medium">Loading GlassChain benchmark index…</p>
          </div>
        )}

        {error && !loading && (
          <div
            className="mx-auto max-w-xl rounded-2xl border p-6"
            style={{
              backgroundColor: 'var(--crimson-tint)',
              borderColor: 'var(--crimson-border)',
              color: 'var(--crimson-ink)',
            }}
          >
            <div className="flex items-start gap-3">
              <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" />
              <div>
                <h2 className="text-sm font-semibold">Unable to load benchmark data</h2>
                <p className="mt-1 font-mono text-xs">{error}</p>
              </div>
            </div>
          </div>
        )}

        {!loading && !error && indexData && (
          <>
            {activeTab === 'overview' && (
              <OverviewView
                runs={allRuns}
                v1AuditSummary={indexData.v1_audit_summary}
                onExploreModels={() => handleTabChange('leaderboard')}
                onInspectCircuits={handleInspectCircuits}
                onInspectTraces={handleInspectTraces}
                onOpenAudit={handleOpenAudit}
                onOpenByor={() => setByorOpen(true)}
              />
            )}

            {activeTab === 'leaderboard' && (
              <LeaderboardView
                runs={allRuns}
                v1AuditSummary={indexData.v1_audit_summary}
                onInspectCircuits={handleInspectCircuits}
                onInspectTraces={handleInspectTraces}
                onOpenAudit={handleOpenAudit}
                onOpenByor={() => setByorOpen(true)}
              />
            )}

            {activeTab === 'circuits' && (
              <CircuitExplorerView
                runs={allRuns}
                selectedRunId={selectedRunId}
                onSelectRun={setSelectedRunId}
                theme={theme}
              />
            )}

            {activeTab === 'traces_audit' && (
              <div className="space-y-6 pb-8">
                {/* Unified Editorial Sub-Switcher */}
                <div className="flex flex-col gap-4 border-b border-[var(--border-hairline)] pb-5 sm:flex-row sm:items-end sm:justify-between">
                  <div>
                    <span className="font-mono text-[11px] font-medium uppercase tracking-[0.08em] text-[var(--faithful)]">
                      Traces &amp; Audit
                    </span>
                    <h1 className="mt-1 text-2xl font-bold tracking-[-0.025em] text-[var(--ink-primary)] sm:text-3xl">
                      {tracesAuditSubTab === 'traces'
                        ? 'Real Model Reasoning Examples'
                        : 'Scientific Rigor & Forensic Audit'}
                    </h1>
                  </div>

                  <div
                    className="inline-flex self-start rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1"
                    role="tablist"
                    aria-label="Traces and Audit views"
                  >
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tracesAuditSubTab === 'traces'}
                      onClick={() => setTracesAuditSubTab('traces')}
                      className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                        tracesAuditSubTab === 'traces'
                          ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                          : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                      }`}
                    >
                      Real Model Examples
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tracesAuditSubTab === 'audit'}
                      onClick={() => setTracesAuditSubTab('audit')}
                      className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                        tracesAuditSubTab === 'audit'
                          ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                          : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                      }`}
                    >
                      5 Scientific Traps We Caught
                    </button>
                  </div>
                </div>

                {tracesAuditSubTab === 'traces' ? (
                  <TraceDebuggerView
                    runs={allRuns}
                    selectedRunId={selectedRunId}
                    onSelectRun={setSelectedRunId}
                  />
                ) : (
                  <ForensicAuditView
                    runs={allRuns}
                    v1AuditSummary={indexData.v1_audit_summary}
                    onJumpToCircuits={handleInspectCircuits}
                    onJumpToTraces={handleInspectTraces}
                  />
                )}
              </div>
            )}
          </>
        )}
      </main>

      <footer className="border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] py-6 text-xs text-[var(--ink-muted)]">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-3 px-4 sm:flex-row sm:px-6 lg:px-8">
          <div className="text-center sm:text-left leading-relaxed">
            <span className="font-semibold text-[var(--ink-primary)]">GlassChain</span> · Schema{' '}
            <code className="font-mono text-[var(--ink-secondary)]">
              {indexData?.schema_version ?? '2.1.0'}
            </code>{' '}
            · Patching &amp; probing standards informed by Zhang &amp; Nanda (ICLR 2024), Hewitt
            &amp; Liang (EMNLP 2019), and Voita &amp; Titov (ACL 2020).
          </div>
          <div className="flex items-center gap-5 shrink-0">
            <a
              href="https://github.com/ashioyajotham/cot-faithfulness-mech-interp"
              target="_blank"
              rel="noopener noreferrer"
              className="transition-colors hover:text-[var(--faithful)]"
            >
              Repository
            </a>
            <a
              href="https://ashioyajotham.github.io/"
              target="_blank"
              rel="noopener noreferrer"
              className="transition-colors hover:text-[var(--faithful)]"
            >
              Victor Ashioya
            </a>
          </div>
        </div>
      </footer>

      <ByorModal
        isOpen={byorOpen}
        onClose={() => setByorOpen(false)}
        uploadedRuns={uploadedRuns}
        onAddRun={handleAddByorRun}
        onRemoveRun={handleRemoveByorRun}
      />
    </div>
  );
};

export default App;
