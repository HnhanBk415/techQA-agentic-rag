import { Database, History, Loader2 } from 'lucide-react';

export default function Header({ health, auditCount, onOpenAudit }) {
  let dotClass = 'bg-warn';
  let statusText = 'Connecting...';
  let pillClass = 'border-border-hair bg-panel-muted text-ink-muted';

  if (health) {
    if (health.ready) {
      dotClass = 'bg-ok';
      statusText = `Ready · ${String(health.device || 'cpu').toUpperCase()}`;
      pillClass = 'border-ok-border/70 bg-ok-tint/60 text-ok';
    } else if (health.loading) {
      dotClass = 'bg-cobalt animate-pulse';
      statusText = 'Warming up...';
      pillClass = 'border-cobalt-border/80 bg-cobalt-tint/70 text-cobalt';
    } else if (health.error) {
      dotClass = 'bg-err';
      statusText = 'Load error';
      pillClass = 'border-err-border bg-err-tint text-err';
    } else if (!health.db_ok) {
      dotClass = 'bg-warn';
      statusText = 'PostgreSQL offline';
      pillClass = 'border-warn-border/80 bg-warn-tint/70 text-warn-ink';
    }
  }

  const showWarmupBanner = Boolean(health && health.loading);
  const showDbBanner = Boolean(health && !health.loading && health.models_ready && !health.db_ok);

  return (
    <header className="w-full bg-panel border-b border-border-hair">
      <div className="w-full max-w-[1360px] mx-auto px-6 h-12 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <span
              className="w-6 h-6 rounded bg-cobalt text-on-cobalt inline-flex items-center justify-center font-mono text-[11px] font-semibold tracking-tight shrink-0"
              aria-hidden="true"
            >
              TQ
            </span>
            <h1 className="font-sans text-nav text-ink truncate">TechQA Agentic RAG</h1>
          </div>
          <span className="hidden sm:inline-block h-3.5 w-px bg-border-hair" aria-hidden="true" />
          <span className="hidden sm:inline-flex items-center gap-1.5 font-mono text-mono-xs text-ink-muted">
            <Database className="w-3.5 h-3.5 text-ink-muted/80" aria-hidden="true" />
            <span>
              {health?.db_chunks
                ? `${Number(health.db_chunks).toLocaleString()} chunks`
                : '28,481 IBM docs'}
            </span>
          </span>
        </div>

        <div className="flex items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={onOpenAudit}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-border-hair bg-panel hover:bg-panel-muted hover:border-border-strong font-sans text-label-xs text-ink-secondary hover:text-ink transition-colors cursor-pointer"
          >
            <History className="w-3.5 h-3.5 text-ink-muted" aria-hidden="true" />
            <span>Audit</span>
            {auditCount > 0 && (
              <span className="px-1.5 py-0 rounded-full bg-cobalt-tint text-cobalt font-mono text-[11px] leading-4 tabular-nums">
                {auditCount}
              </span>
            )}
          </button>

          <div
            className={`inline-flex items-center gap-2 px-2.5 py-1 rounded-full border font-mono text-mono-xs shrink-0 transition-colors ${pillClass}`}
            title={health?.loading_stage || health?.db_error || health?.gemini_model || ''}
          >
            <span className={`w-1.5 h-1.5 rounded-full ${dotClass}`} aria-hidden="true" />
            <span>{statusText}</span>
          </div>
        </div>
      </div>

      {showWarmupBanner && (
        <div className="border-t border-cobalt-border/60 bg-cobalt-tint/60">
          <div className="w-full max-w-[1360px] mx-auto px-6 py-1.5 flex items-center gap-2 font-sans text-label-xs text-cobalt">
            <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" aria-hidden="true" />
            <span className="truncate">
              {health.loading_stage || 'Loading embedding model, BM25 index, and reranker...'}
            </span>
            <span className="hidden md:inline text-cobalt/75 font-normal">
              — you can send a query now and it will run automatically once ready.
            </span>
          </div>
        </div>
      )}

      {showDbBanner && (
        <div className="border-t border-warn-border/60 bg-warn-tint/70">
          <div className="w-full max-w-[1360px] mx-auto px-6 py-1.5 flex items-center justify-between gap-2 font-sans text-label-xs text-warn-ink">
            <span>
              PostgreSQL (pgvector) chưa kết nối. Hãy mở Docker Desktop và chạy{' '}
              <code className="font-mono text-mono-xs bg-panel/80 border border-warn-border/60 px-1.5 py-0.5 rounded-sm">
                docker compose up -d
              </code>
              .
            </span>
          </div>
        </div>
      )}
    </header>
  );
}
