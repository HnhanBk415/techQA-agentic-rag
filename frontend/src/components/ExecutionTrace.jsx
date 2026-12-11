import { Check, GitBranch } from 'lucide-react';
import { formatDuration } from '../services/api';

const MODE_TITLES = {
  dense: 'Execution Trace - Dense',
  hybrid: 'Execution Trace - Hybrid',
  hybrid_rerank: 'Execution Trace - Hybrid + Rerank',
  agentic: 'Execution Trace - Agentic',
};

const MODE_PREVIEW_STEPS = {
  dense: [
    { index: 1, title: 'Dense Search (pgvector)' },
    { index: 2, title: 'Expand Context' },
    { index: 3, title: 'Generate Answer' },
  ],
  hybrid: [
    { index: 1, title: 'Hybrid Search (Dense + BM25)' },
    { index: 2, title: 'Expand Context' },
    { index: 3, title: 'Generate Answer' },
  ],
  hybrid_rerank: [
    { index: 1, title: 'Hybrid Search (Dense + BM25)' },
    { index: 2, title: 'CrossEncoder Rerank' },
    { index: 3, title: 'Expand Context' },
    { index: 4, title: 'Generate Answer' },
  ],
  agentic: [
    { index: 1, title: 'Hybrid + Rerank (#1)' },
    { index: 2, title: 'Grade Evidence' },
    { index: 3, title: 'Rewrite Query & Corrective Rerank (#2)', badge: 'If insufficient' },
    { index: 4, title: 'Generate Answer / Abstain' },
  ],
};

function parseBadgeAndSources(step) {
  const rawBadge = step.badge || '';
  const explicitSources = Array.isArray(step.sources) ? step.sources : [];
  const legacyMatch = rawBadge.match(/^Sufficient\s*\(([^)]+)\)$/i);
  if (legacyMatch) {
    const extracted = legacyMatch[1].match(/S\d+/g) || [];
    return {
      badgeText: 'Sufficient',
      sources: explicitSources.length ? explicitSources : extracted,
    };
  }
  return {
    badgeText: rawBadge || null,
    sources: explicitSources,
  };
}

export default function ExecutionTrace({ steps, mode, isRunning, liveElapsed, onCiteClick }) {
  const completedCount = steps.filter((s) => !s.running).length;
  const rewriteCount = steps.filter((s) => s.node === 'rewrite_query').length;
  const headerTitle = MODE_TITLES[mode] || 'Execution Trace';
  const previewSteps = MODE_PREVIEW_STEPS[mode] || MODE_PREVIEW_STEPS.agentic;

  let summary = `${previewSteps.length} steps · Ready`;
  if (isRunning && steps.length > 0) {
    summary = `Step ${steps.length} running...`;
  } else if (isRunning) {
    summary = 'Starting...';
  } else if (completedCount > 0) {
    summary =
      rewriteCount > 0
        ? `${completedCount} steps · ${rewriteCount} rewrite loop`
        : `${completedCount} steps`;
  }

  return (
    <section
      aria-label="Execution Trace"
      className="bg-panel border border-border-hair rounded-md shadow-[0_1px_2px_rgba(0,0,0,0.03)]"
    >
      <header className="px-5 py-2.5 border-b border-border-hair bg-panel-muted rounded-t-md flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <GitBranch className="w-4 h-4 text-cobalt shrink-0" aria-hidden="true" />
          <h2 className="font-sans text-label text-ink font-semibold truncate">{headerTitle}</h2>
        </div>
        <span className="font-mono text-mono-xs text-ink-muted tabular-nums shrink-0">
          {summary}
        </span>
      </header>

      <div className="px-5 py-4">
        {steps.length === 0 ? (
          <ol className="flex flex-col">
            {previewSteps.map((step, idx) => {
              const isLast = idx === previewSteps.length - 1;
              return (
                <li key={`preview-${mode}-${step.index}`} className="flex items-stretch gap-3.5">
                  <div className="w-4 flex flex-col items-center shrink-0">
                    <span
                      className="mt-0.5 w-4 h-4 rounded-full bg-panel border-2 border-border-strong flex items-center justify-center shrink-0"
                      aria-hidden="true"
                    />
                    {!isLast && <span className="w-px flex-1 bg-border-hair my-1 min-h-3" />}
                  </div>
                  <div
                    className={`flex-1 min-w-0 flex items-center justify-between gap-3 ${
                      isLast ? '' : 'pb-3'
                    }`}
                  >
                    <div className="flex flex-wrap items-center gap-2 min-w-0">
                      <span className="font-sans text-label text-ink-muted">
                        Step {step.index}: {step.title}
                      </span>
                      {step.badge && (
                        <span className="px-2 py-0.5 rounded bg-panel-muted border border-border-hair text-ink-muted font-sans text-[11px] leading-4 whitespace-nowrap">
                          {step.badge}
                        </span>
                      )}
                    </div>
                    <span className="font-mono text-mono-xs text-ink-muted/60 tabular-nums shrink-0">
                      —
                    </span>
                  </div>
                </li>
              );
            })}
          </ol>
        ) : (
          <ol className="flex flex-col">
            {steps.map((step, idx) => {
              const isLast = idx === steps.length - 1;
              const isWarn = !step.running && step.tone === 'warn';
              const isDoneOk = !step.running && !isWarn;
              const { badgeText, sources } = parseBadgeAndSources(step);

              const badgeClass =
                step.tone === 'ok'
                  ? 'bg-ok-tint/80 border-ok-border/70 text-ok'
                  : 'bg-warn-tint/90 border-warn-border/80 text-warn-ink';

              const durationText = step.running
                ? formatDuration(liveElapsed)
                : formatDuration(step.duration_s);

              return (
                <li key={`${step.index}-${step.node}`} className="flex items-stretch gap-3.5">
                  <div className="w-4 flex flex-col items-center shrink-0">
                    {step.running ? (
                      <span
                        className="mt-0.5 w-4 h-4 rounded-full bg-cobalt-tint border-2 border-cobalt flex items-center justify-center shrink-0"
                        aria-hidden="true"
                      >
                        <span className="w-1.5 h-1.5 rounded-full bg-cobalt animate-pulse" />
                      </span>
                    ) : isWarn ? (
                      <span
                        className="mt-0.5 w-4 h-4 rounded-full bg-warn-tint border-2 border-warn flex items-center justify-center shrink-0"
                        aria-hidden="true"
                      >
                        <span className="w-1.5 h-1.5 rounded-full bg-warn" />
                      </span>
                    ) : (
                      <span
                        className="mt-0.5 w-4 h-4 rounded-full bg-ok border-2 border-ok text-white flex items-center justify-center shrink-0"
                        aria-hidden="true"
                      >
                        <Check className="w-2.5 h-2.5 stroke-[3]" />
                      </span>
                    )}
                    {!isLast && <span className="w-px flex-1 bg-border-hair my-1 min-h-3" />}
                  </div>

                  <div className={`flex-1 min-w-0 flex flex-col gap-1.5 ${isLast ? '' : 'pb-3.5'}`}>
                    <div className="flex items-center justify-between gap-3">
                      <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                        <span className="font-sans text-label font-semibold text-ink mr-0.5">
                          Step {step.index}: {step.title}
                        </span>
                        {badgeText && (
                          <span
                            className={`px-2 py-0.5 rounded border font-sans text-[11px] font-medium leading-4 whitespace-nowrap ${badgeClass}`}
                          >
                            {badgeText}
                          </span>
                        )}
                        {sources.map((label) => (
                          <button
                            key={label}
                            type="button"
                            onClick={() => onCiteClick?.(label)}
                            className="px-1.5 py-0.5 rounded-sm bg-cobalt-tint border border-cobalt-border text-cobalt font-mono text-[11px] leading-4 hover:bg-cobalt hover:text-on-cobalt transition-colors cursor-pointer"
                          >
                            [{label}]
                          </button>
                        ))}
                      </div>
                      <span
                        className={`font-mono text-mono-xs tabular-nums shrink-0 ${
                          step.running
                            ? 'text-cobalt font-medium'
                            : isDoneOk
                              ? 'text-ok font-medium'
                              : 'text-warn-ink font-medium'
                        }`}
                      >
                        {durationText}
                      </span>
                    </div>

                    {step.rewritten_query && (
                      <div className="rounded bg-panel-muted border border-border-hair px-3 py-2 font-mono text-mono-xs text-ink break-words">
                        {step.rewritten_query}
                      </div>
                    )}
                  </div>
                </li>
              );
            })}
          </ol>
        )}
      </div>
    </section>
  );
}
