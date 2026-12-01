import React from 'react';
import { Github, Moon, Sun, Upload } from 'lucide-react';

export type TabId = 'overview' | 'leaderboard' | 'circuits' | 'traces_audit';

interface HeaderProps {
  activeTab: TabId;
  onTabChange: (tab: TabId) => void;
  uploadedCount: number;
  theme: 'light' | 'dark';
  onToggleTheme: () => void;
  onOpenByor: () => void;
}

const NAV_ITEMS: { id: TabId; label: string }[] = [
  { id: 'overview', label: 'Overview' },
  { id: 'leaderboard', label: 'Models' },
  { id: 'circuits', label: 'Circuit Lab' },
  { id: 'traces_audit', label: 'Traces & Audit' },
];

export const GlassChainMark: React.FC<{ className?: string }> = ({ className = 'h-7 w-7' }) => (
  <svg
    viewBox="0 0 32 32"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    aria-hidden="true"
  >
    <rect width="32" height="32" rx="7" fill="#101815" />
    <path
      d="M7.5 19.5 C 9.5 6.5, 22.5 6.5, 24.5 19.5"
      stroke="#FBBF24"
      strokeWidth="2"
      strokeLinecap="round"
      strokeDasharray="2.5 2.5"
    />
    <path
      d="M7.5 21.5 L 16 21.5 L 24.5 21.5"
      stroke="#34D399"
      strokeWidth="2.1"
      strokeLinecap="round"
    />
    <circle cx="7.5" cy="21.5" r="3" fill="#101815" stroke="#34D399" strokeWidth="2" />
    <circle cx="16" cy="21.5" r="3" fill="#34D399" />
    <circle cx="24.5" cy="21.5" r="3" fill="#101815" stroke="#34D399" strokeWidth="2" />
    <circle cx="16" cy="9.8" r="1.6" fill="#FBBF24" />
  </svg>
);

export const Header: React.FC<HeaderProps> = ({
  activeTab,
  onTabChange,
  uploadedCount,
  theme,
  onToggleTheme,
  onOpenByor,
}) => {
  return (
    <header
      className="sticky top-0 z-30 border-b border-[var(--border-hairline)] backdrop-blur-md"
      style={{
        backgroundColor:
          theme === 'dark' ? 'rgba(10, 13, 11, 0.86)' : 'rgba(247, 246, 242, 0.88)',
      }}
    >
      <div className="mx-auto max-w-6xl px-4 sm:px-6 lg:px-8">
        <div className="flex h-16 items-center justify-between gap-4">
          {/* Left: Brand */}
          <button
            type="button"
            onClick={() => onTabChange('overview')}
            className="group flex items-center gap-2.5 text-left focus:outline-none cursor-pointer shrink-0"
          >
            <GlassChainMark className="h-7 w-7 transition-transform duration-150 group-hover:scale-[1.03]" />
            <div className="flex items-baseline gap-2">
              <span className="text-[17px] font-bold tracking-[-0.02em] text-[var(--ink-primary)]">
                GlassChain
              </span>
              <span className="font-mono text-[11px] font-medium text-[var(--ink-muted)]">
                v2.1
              </span>
            </div>
          </button>

          {/* Center: 4 Calm Navigation Tabs (Desktop) */}
          <nav className="hidden md:flex items-center gap-1" aria-label="Primary navigation">
            {NAV_ITEMS.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onTabChange(item.id)}
                  className={`relative rounded-lg px-3.5 py-1.5 text-[13px] font-medium transition-colors cursor-pointer ${
                    isActive
                      ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs ring-1 ring-[var(--border-hairline)]'
                      : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]/70'
                  }`}
                >
                  {item.label}
                  {isActive && (
                    <span
                      className="absolute bottom-0 left-3 right-3 h-[2px] rounded-full"
                      style={{ backgroundColor: 'var(--faithful)' }}
                    />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Right: Compact Utility Controls */}
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={onToggleTheme}
              aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
              title={theme === 'dark' ? 'Warm Archival Light' : 'Obsidian Dark'}
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)] cursor-pointer"
            >
              {theme === 'dark' ? (
                <Sun className="h-3.5 w-3.5" />
              ) : (
                <Moon className="h-3.5 w-3.5" />
              )}
            </button>

            <button
              type="button"
              onClick={onOpenByor}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 text-xs font-medium text-[var(--ink-primary)] transition-colors hover:border-[var(--faithful)] hover:text-[var(--faithful)] cursor-pointer"
            >
              <Upload className="h-3.5 w-3.5" />
              <span>Load Run</span>
              {uploadedCount > 0 && (
                <span className="ml-0.5 rounded-full bg-[var(--faithful-tint)] px-1.5 py-0.2 font-mono text-[10px] font-semibold text-[var(--faithful-ink)]">
                  +{uploadedCount}
                </span>
              )}
            </button>

            <a
              href="https://github.com/ashioyajotham/cot-faithfulness-mech-interp"
              target="_blank"
              rel="noopener noreferrer"
              aria-label="View GlassChain on GitHub"
              title="GitHub Repository"
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
            >
              <Github className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>

        {/* Mobile navigation row */}
        <nav
          className="flex md:hidden items-center gap-1 overflow-x-auto pb-2.5 pt-0.5"
          aria-label="Mobile navigation"
        >
          {NAV_ITEMS.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onTabChange(item.id)}
                className={`shrink-0 rounded-lg px-3 py-1 text-xs font-medium transition-colors cursor-pointer ${
                  isActive
                    ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] ring-1 ring-[var(--border-hairline)]'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
};
