import { useState } from 'react';
import { AlertCircle, Check, Copy, RotateCcw, ShieldAlert } from 'lucide-react';
import { formatDuration } from '../services/api';

function renderInlineNodes(text, onCiteClick, keyPrefix) {
  const normalized = String(text || '').replace(/(\[S\d+(?:\s*,\s*S?\d+)*\])\s+([.,;:])/g, '$1$2');
  const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*|\[S\d+(?:\s*,\s*S?\d+)*\])/g;
  const parts = normalized.split(tokenRe);
  const nodes = [];

  parts.forEach((part, idx) => {
    if (!part) return;
    const key = `${keyPrefix}-${idx}`;

    if (part.startsWith('`') && part.endsWith('`') && part.length >= 2) {
      nodes.push(
        <code
          key={key}
          className="font-mono text-mono-sm bg-ground border border-border-hair px-1.5 py-0.5 rounded-sm text-ink"
        >
          {part.slice(1, -1)}
        </code>
      );
      return;
    }

    if (part.startsWith('**') && part.endsWith('**') && part.length >= 4) {
      nodes.push(
        <strong key={key} className="font-semibold text-ink">
          {renderInlineNodes(part.slice(2, -2), onCiteClick, `${key}-b`)}
        </strong>
      );
      return;
    }

    const citeMatch = part.match(/^\[S(\d+(?:\s*,\s*S?\d+)*)\]$/);
    if (citeMatch) {
      const nums = citeMatch[1].match(/\d+/g) || [];
      nums.forEach((num, cIdx) => {
        const label = `S${num}`;
        nodes.push(
          <button
            key={`${key}-c${cIdx}`}
            type="button"
            onClick={() => onCiteClick(label)}
            className="inline-flex items-center px-1.5 py-0 ml-1 rounded-sm bg-cobalt-tint border border-cobalt-border text-cobalt font-mono text-[11px] leading-[17px] hover:bg-cobalt hover:text-on-cobalt transition-colors align-[1px] cursor-pointer"
          >
            [{label}]
          </button>
        );
      });
      return;
    }

    nodes.push(part);
  });

  return nodes;
}

function AnswerMarkdown({ text, onCiteClick }) {
  const blocks = String(text || '')
    .trim()
    .split(/\n\s*\n/);

  if (!blocks.length || (blocks.length === 1 && !blocks[0])) {
    return <p className="text-body-sm text-ink-muted">(Empty response)</p>;
  }

  return blocks.map((block, bIdx) => {
    const lines = block
      .split('\n')
      .map((line) => line.trimEnd())
      .filter(Boolean);
    if (!lines.length) return null;

    const segments = [];
    lines.forEach((line) => {
      const type = /^\s*[-*]\s+/.test(line)
        ? 'ul'
        : /^\s*\d+[.)]\s+/.test(line)
          ? 'ol'
          : 'p';
      const last = segments[segments.length - 1];
      if (last && last.type === type) {
        last.lines.push(line);
      } else {
        segments.push({ type, lines: [line] });
      }
    });

    return (
      <div key={`b-${bIdx}`} className="flex flex-col gap-1.5">
        {segments.map((seg, sIdx) => {
          if (seg.type === 'ul') {
            return (
              <ul key={`s-${bIdx}-${sIdx}`} className="list-disc pl-5 flex flex-col gap-1">
                {seg.lines.map((line, lIdx) => (
                  <li key={`li-${bIdx}-${sIdx}-${lIdx}`}>
                    {renderInlineNodes(
                      line.replace(/^\s*[-*]\s+/, ''),
                      onCiteClick,
                      `ul-${bIdx}-${sIdx}-${lIdx}`
                    )}
                  </li>
                ))}
              </ul>
            );
          }
          if (seg.type === 'ol') {
            return (
              <ol key={`s-${bIdx}-${sIdx}`} className="list-decimal pl-5 flex flex-col gap-1">
                {seg.lines.map((line, lIdx) => (
                  <li key={`li-${bIdx}-${sIdx}-${lIdx}`}>
                    {renderInlineNodes(
                      line.replace(/^\s*\d+[.)]\s+/, ''),
                      onCiteClick,
                      `ol-${bIdx}-${sIdx}-${lIdx}`
                    )}
                  </li>
                ))}
              </ol>
            );
          }
          return (
            <p key={`s-${bIdx}-${sIdx}`}>
              {seg.lines.map((line, lIdx) => (
                <span key={`ln-${bIdx}-${sIdx}-${lIdx}`}>
                  {lIdx > 0 && <br />}
                  {renderInlineNodes(line, onCiteClick, `p-${bIdx}-${sIdx}-${lIdx}`)}
                </span>
              ))}
            </p>
          );
        })}
      </div>
    );
  });
}

export default function AnswerPanel({
  result,
  isRunning,
  statusMessage,
  error,
  onCiteClick,
  onRetry,
}) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    if (!result?.answer) return;
    try {
      await navigator.clipboard.writeText(result.answer);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // clipboard unavailable
    }
  };

  let badge = null;
  if (isRunning) {
    badge = {
      text: 'Running',
      cls: 'bg-cobalt-tint border-cobalt-border text-cobalt',
    };
  } else if (error) {
    badge = {
      text: 'Error',
      cls: 'bg-err-tint border-err-border text-err',
    };
  } else if (result) {
    badge =
      result.status === 'abstained'
        ? {
            text: 'Insufficient Evidence',
            cls: 'bg-warn-tint border-warn-border text-warn-ink',
          }
        : {
            text: 'Answered',
            cls: 'bg-ok-tint border-ok-border text-ok',
          };
  }

  const metaText =
    !isRunning && result
      ? `${formatDuration(result.total_seconds)} · ${
          result.client_calls === 1 ? '1 call' : `${result.client_calls} calls`
        }`
      : '';

  return (
    <section
      id="answer-panel"
      aria-label="Answer"
      className="bg-panel border border-border-hair rounded-md shadow-[0_1px_2px_rgba(0,0,0,0.03)]"
    >
      <header className="px-5 py-2.5 border-b border-border-hair bg-panel-muted rounded-t-md flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <h2 className="font-sans text-section uppercase text-ink-secondary">Answer</h2>
          {badge && (
            <span
              className={`px-2 py-0.5 rounded-full border font-sans text-label-xs whitespace-nowrap ${badge.cls}`}
            >
              {badge.text}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2.5 shrink-0">
          {metaText && (
            <span className="font-mono text-mono-xs text-ink-muted tabular-nums">{metaText}</span>
          )}
          {!isRunning && result && result.status === 'answered' && (
            <button
              type="button"
              onClick={handleCopy}
              title="Copy answer"
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-border-hair bg-panel text-ink-secondary hover:text-ink hover:border-border-strong font-sans text-label-xs transition-colors cursor-pointer"
            >
              {copied ? (
                <>
                  <Check className="w-3 h-3 text-ok" aria-hidden="true" />
                  <span className="text-ok">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" aria-hidden="true" />
                  <span>Copy</span>
                </>
              )}
            </button>
          )}
        </div>
      </header>

      <div className="px-5 py-4 flex flex-col gap-3 text-prose text-ink">
        {isRunning ? (
          <div className="flex flex-col gap-3" aria-busy="true">
            {statusMessage && (
              <p className="font-sans text-body-sm text-cobalt">{statusMessage}</p>
            )}
            <div className="space-y-2.5 animate-pulse">
              <div className="h-3.5 bg-ground rounded w-11/12" />
              <div className="h-3.5 bg-ground rounded w-full" />
              <div className="h-3.5 bg-ground rounded w-4/5" />
            </div>
          </div>
        ) : error ? (
          <div className="rounded bg-err-tint border border-err-border px-4 py-3 flex items-start justify-between gap-3">
            <div className="flex items-start gap-2.5 min-w-0">
              <AlertCircle className="w-4 h-4 text-err shrink-0 mt-0.5" aria-hidden="true" />
              <p className="font-sans text-body-sm text-err break-words">{error}</p>
            </div>
            {onRetry && (
              <button
                type="button"
                onClick={onRetry}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-panel border border-err-border text-err hover:bg-err-tint font-sans text-label-xs shrink-0 cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" aria-hidden="true" />
                <span>Retry</span>
              </button>
            )}
          </div>
        ) : result ? (
          result.status === 'abstained' ? (
            <div className="rounded bg-warn-tint border border-warn-border px-4 py-3.5 flex items-start gap-3">
              <ShieldAlert className="w-4 h-4 text-warn-ink shrink-0 mt-0.5" aria-hidden="true" />
              <div className="flex flex-col gap-1">
                <div className="font-mono text-mono-sm text-warn-ink font-medium">
                  INSUFFICIENT_EVIDENCE
                </div>
                <p className="font-sans text-body-sm text-warn-ink/90">
                  The retrieved IBM technical support documents do not contain enough evidence to
                  answer this question reliably.
                </p>
              </div>
            </div>
          ) : (
            <AnswerMarkdown text={result.answer} onCiteClick={onCiteClick} />
          )
        ) : (
          <p className="font-sans text-body-sm text-ink-muted">
            Select a RAG configuration or example above and click{' '}
            <span className="font-medium text-ink-secondary">Send</span> (or{' '}
            <kbd className="font-mono text-mono-xs bg-ground border border-border-hair px-1.5 py-0.5 rounded-sm text-ink">
              Ctrl+Enter
            </kbd>
            ) to run a live query.
          </p>
        )}
      </div>
    </section>
  );
}
