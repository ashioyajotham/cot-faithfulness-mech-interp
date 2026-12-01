import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  CheckCircle2,
  Copy,
  GitPullRequest,
  Terminal,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { BenchmarkManifest, countPassingRigor, validateManifestJson } from '../types/manifest';
import { formatModelDisplayName } from './formatters';

interface ByorModalProps {
  isOpen: boolean;
  onClose: () => void;
  uploadedRuns: BenchmarkManifest[];
  onAddRun: (manifest: BenchmarkManifest) => void;
  onRemoveRun: (runId: string) => void;
}

const CLI_SNIPPET = `# 1. Install GlassChain with model support
pip install -e ".[models]"

# 2. Run a v2-rigor audited benchmark & emit manifest.json
glasschain run \\
  --model gemma2-2b-it \\
  --task arithmetic \\
  --n-pairs 300 \\
  --out results/gemma2_2b_v2/manifest.json`;

export const ByorModal: React.FC<ByorModalProps> = ({
  isOpen,
  onClose,
  uploadedRuns,
  onAddRun,
  onRemoveRun,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [errors, setErrors] = useState<string[]>([]);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!isOpen) return;
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', handleEsc);
    return () => document.removeEventListener('keydown', handleEsc);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const processFile = async (file: File) => {
    setErrors([]);
    setSuccessMsg(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const res = validateManifestJson(parsed);
      if (!res.valid || !res.manifest) {
        setErrors(res.errors);
        return;
      }
      onAddRun(res.manifest);
      const { passed, total } = countPassingRigor(res.manifest.rigor);
      setSuccessMsg(
        `Loaded ${formatModelDisplayName(res.manifest.provenance)} (${res.manifest.provenance.run_id}) — Rigor ${passed}/${total}. Overlaid across Overview, Models, Circuit Lab, and Traces.`,
      );
    } catch (err) {
      setErrors([
        err instanceof Error
          ? `Failed to parse JSON: ${err.message}`
          : 'Failed to parse JSON file.',
      ]);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void processFile(file);
    }
  };

  const handleCopyCli = async () => {
    try {
      await navigator.clipboard.writeText(CLI_SNIPPET);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API unavailable
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-labelledby="byor-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="relative max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-elevated)]"
        style={{ boxShadow: 'var(--shadow-popover)' }}
      >
        {/* Modal Header */}
        <div className="sticky top-0 z-10 flex items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-6 py-4">
          <div>
            <h2
              id="byor-title"
              className="text-base font-bold tracking-[-0.015em] text-[var(--ink-primary)]"
            >
              Load Run (Bring Your Own Manifest)
            </h2>
            <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
              Drop a <code className="font-mono text-[var(--faithful)]">manifest.json</code> from{' '}
              <code className="font-mono text-[var(--ink-secondary)]">glasschain run</code> to
              inspect it locally in your browser.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[var(--ink-muted)] transition-colors hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)] cursor-pointer"
            aria-label="Close modal"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="space-y-6 p-6">
          {/* Drag-and-Drop Zone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition-colors cursor-pointer"
            style={
              isDragging
                ? {
                    borderColor: 'var(--faithful)',
                    backgroundColor: 'var(--faithful-tint)',
                  }
                : {
                    borderColor: 'var(--border-strong)',
                    backgroundColor: 'var(--bg-subtle)',
                  }
            }
          >
            <div
              className="mb-3 flex h-10 w-10 items-center justify-center rounded-full"
              style={{
                backgroundColor: 'var(--faithful-tint)',
                color: 'var(--faithful)',
              }}
            >
              <Upload className="h-5 w-5" />
            </div>
            <p className="text-sm font-semibold text-[var(--ink-primary)]">
              Drag &amp; drop a <code className="font-mono text-[var(--faithful)]">manifest.json</code>{' '}
              file here
            </p>
            <p className="mt-1 text-xs text-[var(--ink-muted)]">
              Validated client-side against GlassChain Schema v2.1.0 — nothing leaves your browser.
            </p>
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,application/json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void processFile(f);
                e.target.value = '';
              }}
            />
          </div>

          {/* Validation Errors */}
          {errors.length > 0 && (
            <div
              className="rounded-xl border p-4"
              style={{
                backgroundColor: 'var(--crimson-tint)',
                borderColor: 'var(--crimson-border)',
                color: 'var(--crimson-ink)',
              }}
            >
              <div className="flex items-start gap-2.5">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <div className="space-y-1 text-xs">
                  <p className="font-semibold">Schema validation failed:</p>
                  <ul className="list-disc pl-4 space-y-0.5 font-mono">
                    {errors.map((err, i) => (
                      <li key={i}>{err}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          )}

          {/* Success Feedback */}
          {successMsg && (
            <div
              className="rounded-xl border p-4"
              style={{
                backgroundColor: 'var(--faithful-tint)',
                borderColor: 'var(--faithful-border)',
                color: 'var(--faithful-ink)',
              }}
            >
              <div className="flex items-start gap-2.5">
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
                <p className="text-xs font-medium leading-relaxed">{successMsg}</p>
              </div>
            </div>
          )}

          {/* Loaded Local Runs */}
          {uploadedRuns.length > 0 && (
            <div>
              <h3 className="mb-2 font-mono text-[11px] font-semibold uppercase tracking-[0.08em] text-[var(--ink-muted)]">
                Loaded Local Runs ({uploadedRuns.length})
              </h3>
              <div className="divide-y divide-[var(--border-hairline)] rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60">
                {uploadedRuns.map((run) => {
                  const { passed, total } = countPassingRigor(run.rigor);
                  return (
                    <div
                      key={run.provenance.run_id}
                      className="flex items-center justify-between px-4 py-2.5 text-xs"
                    >
                      <div className="min-w-0">
                        <p className="font-semibold text-[var(--ink-primary)] truncate">
                          {formatModelDisplayName(run.provenance)}{' '}
                          <span className="font-mono font-normal text-[var(--ink-muted)]">
                            ({run.provenance.task})
                          </span>
                        </p>
                        <p className="font-mono text-[11px] text-[var(--ink-muted)] truncate">
                          {run.provenance.run_id} · Rigor {passed}/{total} ·{' '}
                          {run.patching.head_stats.length} heads
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => onRemoveRun(run.provenance.run_id)}
                        className="ml-3 rounded-md p-1.5 text-[var(--ink-muted)] hover:bg-[var(--crimson-tint)] hover:text-[var(--crimson)] cursor-pointer"
                        title="Remove uploaded run"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* CLI Quickstart */}
          <div
            className="rounded-xl border border-[var(--border-hairline)] p-4"
            style={{
              backgroundColor: 'var(--code-bg)',
              color: 'var(--code-ink)',
            }}
          >
            <div className="mb-2.5 flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-medium opacity-85">
                <Terminal className="h-3.5 w-3.5 text-[#34D399]" />
                <span>Generate a Schema v2.1.0 Manifest via CLI</span>
              </div>
              <button
                type="button"
                onClick={handleCopyCli}
                className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/5 px-2.5 py-1 text-[11px] font-medium text-white/90 transition-colors hover:bg-white/10 cursor-pointer"
              >
                {copied ? (
                  <>
                    <Check className="h-3 w-3 text-[#34D399]" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3" />
                    <span>Copy</span>
                  </>
                )}
              </button>
            </div>
            <pre className="overflow-x-auto whitespace-pre-wrap break-words font-mono text-xs leading-relaxed">
              {CLI_SNIPPET}
            </pre>
          </div>

          {/* Public Submission Guide */}
          <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/70 p-4">
            <div className="flex items-start gap-2.5">
              <GitPullRequest className="mt-0.5 h-4 w-4 shrink-0 text-[var(--faithful)]" />
              <div className="space-y-1 text-xs text-[var(--ink-secondary)]">
                <p className="font-semibold text-[var(--ink-primary)]">
                  Submit to the Public GlassChain Leaderboard
                </p>
                <p className="leading-relaxed">
                  Open a PR adding your validated{' '}
                  <code className="font-mono text-[var(--ink-primary)]">manifest.json</code> under{' '}
                  <code className="font-mono text-[var(--ink-primary)]">results/submissions/</code>.
                  GitHub Actions runs{' '}
                  <code className="font-mono text-[var(--ink-primary)]">glasschain validate</code>{' '}
                  to verify all 10 rigor checks before publishing.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
