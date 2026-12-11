import { useEffect, useMemo, useState } from 'react';
import { Clock, History, Trash2, X } from 'lucide-react';
import { formatDuration, RAG_MODES } from '../services/api';

const MODE_LABELS = {
  dense: 'Dense',
  hybrid: 'Hybrid',
  hybrid_rerank: 'Hybrid + Rerank',
  agentic: 'Agentic',
};

function formatTime(isoString) {
  try {
    const d = new Date(isoString);
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  } catch {
    return '';
  }
}

export default function AuditDrawer({
  isOpen,
  onClose,
  history,
  activeId,
  onSelect,
  onDelete,
  onClearAll,
}) {
  const [filterMode, setFilterMode] = useState('all');

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  const filtered = useMemo(() => {
    if (filterMode === 'all') return history;
    return history.filter((item) => item.mode === filterMode);
  }, [history, filterMode]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end" role="dialog" aria-modal="true" aria-label="Audit History">
      {/* Backdrop */}
      <div
        className="fixed inset-0 bg-ink/20 backdrop-blur-[1px] transition-opacity"
        onClick={onClose}
        aria-hidden="true"
      />

      {/* Drawer Panel */}
      <div className="relative z-10 w-full max-w-md bg-panel border-l border-border-hair shadow-xl flex flex-col h-full">
        {/* Header */}
        <header className="px-5 py-3.5 border-b border-border-hair bg-panel-muted flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <History className="w-4 h-4 text-cobalt shrink-0" aria-hidden="true" />
            <h2 className="font-sans text-label font-semibold text-ink truncate">
              Audit History ({history.length})
            </h2>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {history.length > 0 && (
              <button
                type="button"
                onClick={onClearAll}
                className="px-2 py-1 rounded border border-border-hair bg-panel text-ink-muted hover:text-err hover:border-err-border font-sans text-label-xs transition-colors cursor-pointer"
              >
                Clear all
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close audit history"
              className="p-1 rounded text-ink-muted hover:text-ink hover:bg-ground transition-colors cursor-pointer"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>
        </header>

        {/* Mode Filter */}
        <div className="px-4 py-2.5 border-b border-border-hair bg-panel flex flex-wrap items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setFilterMode('all')}
            className={`px-2.5 py-1 rounded font-sans text-label-xs transition-colors cursor-pointer ${
              filterMode === 'all'
                ? 'bg-cobalt text-on-cobalt'
                : 'bg-panel-muted text-ink-secondary border border-border-hair hover:text-ink'
            }`}
          >
            All
          </button>
          {RAG_MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setFilterMode(m.id)}
              className={`px-2.5 py-1 rounded font-sans text-label-xs transition-colors cursor-pointer ${
                filterMode === m.id
                  ? 'bg-cobalt text-on-cobalt'
                  : 'bg-panel-muted text-ink-secondary border border-border-hair hover:text-ink'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        {/* History List */}
        <div className="flex-1 overflow-y-auto divide-y divide-border-hair">
          {filtered.length === 0 ? (
            <div className="p-8 text-center flex flex-col items-center gap-2 text-ink-muted">
              <Clock className="w-6 h-6 text-ink-muted/50" aria-hidden="true" />
              <p className="font-sans text-body-sm">
                {history.length === 0
                  ? 'No queries recorded yet. Run a query to see it in the audit log.'
                  : 'No runs match this mode filter.'}
              </p>
            </div>
          ) : (
            filtered.map((entry) => {
              const isActive = entry.id === activeId;
              const isAbstained = entry.result?.status === 'abstained';
              const stepsCount = entry.result?.steps?.length || 0;
              const calls = entry.result?.client_calls ?? 0;

              return (
                <div
                  key={entry.id}
                  className={`group relative border-l-2 transition-colors ${
                    isActive
                      ? 'bg-cobalt-tint/60 border-l-cobalt'
                      : 'bg-panel hover:bg-panel-muted/80 border-l-transparent'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelect(entry)}
                    className="w-full text-left px-4 py-3.5 pr-10 flex flex-col gap-2 cursor-pointer"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span className="px-1.5 py-0.5 rounded bg-ground border border-border-hair font-mono text-mono-xs text-ink font-medium">
                          {MODE_LABELS[entry.mode] || entry.mode}
                        </span>
                        <span
                          className={`px-2 py-0.5 rounded-full border font-sans text-[11px] leading-4 ${
                            isAbstained
                              ? 'bg-warn-tint border-warn-border text-warn-ink'
                              : 'bg-ok-tint border-ok-border text-ok'
                          }`}
                        >
                          {isAbstained ? 'Insufficient' : 'Answered'}
                        </span>
                        {isActive && (
                          <span className="font-mono text-[11px] text-cobalt font-medium">
                            Viewing
                          </span>
                        )}
                      </div>
                      <span className="font-mono text-mono-xs text-ink-muted tabular-nums shrink-0">
                        {formatTime(entry.timestamp)}
                      </span>
                    </div>

                    <p className="font-sans text-body-sm text-ink line-clamp-2 break-words">
                      {entry.question}
                    </p>

                    <div className="flex items-center gap-3 font-mono text-mono-xs text-ink-muted tabular-nums">
                      <span>{formatDuration(entry.result?.total_seconds)}</span>
                      <span>·</span>
                      <span>{stepsCount} steps</span>
                      <span>·</span>
                      <span>{calls === 1 ? '1 call' : `${calls} calls`}</span>
                    </div>
                  </button>

                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDelete(entry.id);
                    }}
                    aria-label="Delete audit entry"
                    title="Delete"
                    className="absolute top-3 right-3 p-1 rounded text-ink-muted/60 opacity-0 group-hover:opacity-100 hover:text-err hover:bg-err-tint transition-all cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
