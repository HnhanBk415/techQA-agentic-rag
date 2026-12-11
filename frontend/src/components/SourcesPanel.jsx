import { useEffect, useState } from 'react';
import { ChevronDown, FileText } from 'lucide-react';
import { formatScore } from '../services/api';

function SourceSkeleton() {
  return (
    <div className="divide-y divide-border-hair animate-pulse">
      {[1, 2, 3].map((idx) => (
        <div key={idx} className="px-4 py-3.5 flex flex-col gap-2">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <div className="h-5 w-8 rounded bg-ground" />
              <div className="h-4 w-36 rounded bg-ground" />
            </div>
            <div className="h-4 w-10 rounded bg-ground" />
          </div>
          <div className="h-3.5 bg-ground rounded w-11/12" />
        </div>
      ))}
    </div>
  );
}

function makeCleanSnippet(text) {
  const lines = String(text || '')
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => {
      if (!line) return false;
      if (/^[*_=~#-]{3,}$/.test(line)) return false;
      if (/^(URL|DOC\s*ID|DOCUMENT\s*ID)\s*:/i.test(line)) return false;
      // Skip IBM keyword dump lines like "Text: netcool; impact; nci; ipl; ..."
      if (/^Text\s*:/i.test(line) && (line.match(/;/g) || []).length >= 3) return false;
      return true;
    })
    .map((line) =>
      line
        .replace(/^Title\s*:\s*/i, '')
        .replace(/\s*-\s*United States\s*$/i, '')
        .replace(/^(?:PROBLEM CONCLUSION|RESOLVING THE PROBLEM|ANSWER|RESOLUTION)\s*[*:]?\s*/i, '')
        .trim()
    )
    .filter(Boolean);

  let snippet = lines.join(' ').replace(/\s+/g, ' ').trim();
  if (!snippet) snippet = String(text || '').replace(/\s+/g, ' ').trim();
  if (snippet && /^[a-z]/.test(snippet)) {
    snippet = `…${snippet}`;
  }
  return snippet;
}

export default function SourcesPanel({
  contexts,
  scoreLabel,
  status,
  isRunning,
  highlightedLabel,
  highlightNonce,
}) {
  const [expandedMap, setExpandedMap] = useState({});
  const [showAll, setShowAll] = useState(false);
  const [flashingLabel, setFlashingLabel] = useState(null);

  const usedContexts = contexts.filter((src) => Boolean(src.supporting));
  const hasUsedFilter = status !== 'abstained' && usedContexts.length > 0;
  const hiddenCount = hasUsedFilter ? contexts.length - usedContexts.length : 0;
  const visibleContexts = hasUsedFilter && !showAll ? usedContexts : contexts;

  useEffect(() => {
    setExpandedMap({});
    setShowAll(false);
    setFlashingLabel(null);
  }, [contexts]);

  useEffect(() => {
    if (!highlightedLabel) return;
    const isHidden =
      hasUsedFilter &&
      !showAll &&
      !usedContexts.some((src) => src.label === highlightedLabel);
    if (isHidden) {
      setShowAll(true);
    }
    setFlashingLabel(highlightedLabel);
    const scrollTimer = setTimeout(() => {
      const card = document.getElementById(`cite-${highlightedLabel}`);
      if (card) {
        card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }, isHidden ? 40 : 0);
    const clearTimer = setTimeout(() => {
      setFlashingLabel((curr) => (curr === highlightedLabel ? null : curr));
    }, 1250);
    return () => {
      clearTimeout(scrollTimer);
      clearTimeout(clearTimer);
    };
  }, [highlightedLabel, highlightNonce, hasUsedFilter, showAll, usedContexts]);

  const toggleExpand = (label) => {
    setExpandedMap((prev) => ({ ...prev, [label]: !prev[label] }));
  };

  const headingLabel = hasUsedFilter && !showAll ? 'Cited Sources' : 'Sources';

  return (
    <aside
      aria-label="Retrieved Sources"
      className="lg:col-span-2 bg-panel border border-border-hair rounded-md shadow-[0_1px_2px_rgba(0,0,0,0.03)]"
    >
      <header className="px-4 py-2.5 border-b border-border-hair bg-panel-muted rounded-t-md flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <h2 className="font-sans text-section uppercase text-ink-secondary truncate">
            {headingLabel} ({isRunning && contexts.length === 0 ? '...' : visibleContexts.length})
          </h2>
          {hiddenCount > 0 && (
            <button
              type="button"
              onClick={() => setShowAll((prev) => !prev)}
              className="px-2 py-0.5 rounded border border-border-hair bg-panel text-ink-muted hover:text-cobalt hover:border-cobalt-border font-sans text-label-xs transition-colors whitespace-nowrap cursor-pointer"
            >
              {showAll ? 'Cited only' : `+${hiddenCount} more`}
            </button>
          )}
        </div>
        <span className="font-mono text-mono-xs text-ink-muted shrink-0">
          {scoreLabel || 'Score'}
        </span>
      </header>

      {isRunning && contexts.length === 0 ? (
        <SourceSkeleton />
      ) : visibleContexts.length === 0 ? (
        <div className="p-5 flex items-center gap-2.5 font-sans text-body-sm text-ink-muted">
          <FileText className="w-4 h-4 text-ink-muted/70 shrink-0" aria-hidden="true" />
          <span>
            Cited sources (<span className="font-mono text-mono-xs">[S1]–[S5]</span>) will appear
            here.
          </span>
        </div>
      ) : (
        <div className="divide-y divide-border-hair">
          {visibleContexts.map((src) => {
            const isSupporting = Boolean(src.supporting);
            const isExpanded = Boolean(expandedMap[src.label]);
            const isFlashing = flashingLabel === src.label;
            const expandedCount = Number(src.expanded_count || 0);
            const snippet = makeCleanSnippet(src.text);

            return (
              <article
                key={`${src.label}-${isFlashing ? highlightNonce : 'idle'}`}
                id={`cite-${src.label}`}
                className={`transition-colors duration-300 border-l-2 ${
                  isFlashing
                    ? 'bg-cobalt-tint border-l-cobalt cite-highlight-ring relative z-10'
                    : isExpanded
                      ? 'bg-panel border-l-cobalt'
                      : 'bg-panel border-l-transparent'
                }`}
              >
                <button
                  type="button"
                  onClick={() => toggleExpand(src.label)}
                  aria-expanded={isExpanded}
                  className="w-full text-left px-4 py-3 flex flex-col gap-1.5 hover:bg-panel-muted/80 transition-colors cursor-pointer"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className={`px-1.5 py-0.5 rounded-sm font-mono text-mono-xs font-medium shrink-0 ${
                          isSupporting
                            ? 'bg-cobalt-tint border border-cobalt-border text-cobalt'
                            : 'bg-ground border border-border-hair text-ink-muted'
                        }`}
                      >
                        [{src.label}]
                      </span>
                      <span
                        className="font-mono text-mono-sm text-ink truncate"
                        title={src.doc_id}
                      >
                        {src.doc_id}
                      </span>
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      <span className="font-mono text-mono-xs text-ink-muted tabular-nums">
                        {formatScore(src.score, scoreLabel)}
                      </span>
                      <ChevronDown
                        className={`w-4 h-4 text-ink-muted transition-transform duration-150 ${
                          isExpanded ? 'rotate-180 text-cobalt' : ''
                        }`}
                        aria-hidden="true"
                      />
                    </div>
                  </div>

                  {!isExpanded && (
                    <p className="font-sans text-body-sm text-ink-muted line-clamp-2 break-words pl-0.5">
                      {snippet}
                    </p>
                  )}
                </button>

                {isExpanded && (
                  <div className="px-4 pb-4 flex flex-col gap-2.5">
                    <div className="rounded bg-panel-muted border border-border-hair p-3 font-sans text-body-sm text-ink-secondary whitespace-pre-wrap break-words max-h-72 overflow-y-auto">
                      {src.text}
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-mono-xs text-ink-muted">
                      <span className="truncate" title={(src.chunk_ids || []).join(', ')}>
                        {(src.chunk_ids || [src.chunk_id]).join(', ')}
                      </span>
                      {expandedCount > 0 && (
                        <span className="px-1.5 py-0.5 rounded bg-ground border border-border-hair text-ink-secondary shrink-0">
                          +{expandedCount} expanded
                        </span>
                      )}
                    </div>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </aside>
  );
}
