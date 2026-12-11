import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Maximize2, Minimize2, Square, X } from 'lucide-react';
import { EXAMPLE_QUERIES, RAG_MODES } from '../services/api';

const MIN_HEIGHT = 68;
const AUTO_MAX_HEIGHT = 220;
const EXPANDED_HEIGHT = 280;

export default function QueryComposer({
  question,
  onQuestionChange,
  mode,
  onModeChange,
  isRunning,
  onSubmit,
  onStop,
}) {
  const textareaRef = useRef(null);
  const [isExpanded, setIsExpanded] = useState(false);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    if (isExpanded) {
      el.style.height = `${Math.max(EXPANDED_HEIGHT, Math.min(el.scrollHeight, 440))}px`;
      return;
    }
    el.style.height = 'auto';
    const nextHeight = Math.max(MIN_HEIGHT, Math.min(el.scrollHeight, AUTO_MAX_HEIGHT));
    el.style.height = `${nextHeight}px`;
  }, [question, isExpanded]);

  const handleKeyDown = (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault();
      if (!isRunning) onSubmit();
    }
  };

  return (
    <section
      aria-label="Query Composer"
      className="bg-panel border border-border-hair rounded-md shadow-[0_1px_2px_rgba(0,0,0,0.03)] focus-within:border-border-strong transition-colors"
    >
      <div className="p-3.5 flex items-end gap-3">
        <div className="relative flex-1">
          <label htmlFor="query-input" className="sr-only">
            Ask an IBM technical support question
          </label>
          <textarea
            ref={textareaRef}
            id="query-input"
            rows={2}
            value={question}
            onChange={(e) => onQuestionChange(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask an IBM technical support question..."
            className="w-full min-h-[68px] resize-y border border-border-hair rounded bg-panel-muted pl-3.5 pr-16 py-2.5 font-sans text-prose text-ink placeholder:text-ink-muted focus:bg-panel focus:border-cobalt focus:ring-1 focus:ring-cobalt focus:outline-none transition-[border-color,background-color] overflow-y-auto"
          />

          <div className="absolute top-2 right-2.5 flex items-center gap-1">
            {question && !isRunning && (
              <button
                type="button"
                onClick={() => onQuestionChange('')}
                aria-label="Clear question"
                title="Clear"
                className="p-1 rounded text-ink-muted hover:text-ink hover:bg-ground transition-colors cursor-pointer"
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            )}
            <button
              type="button"
              onClick={() => setIsExpanded((prev) => !prev)}
              aria-label={isExpanded ? 'Collapse input' : 'Expand input'}
              title={isExpanded ? 'Collapse input' : 'Expand input'}
              className="p-1 rounded text-ink-muted hover:text-cobalt hover:bg-ground transition-colors cursor-pointer"
            >
              {isExpanded ? (
                <Minimize2 className="w-3.5 h-3.5" aria-hidden="true" />
              ) : (
                <Maximize2 className="w-3.5 h-3.5" aria-hidden="true" />
              )}
            </button>
          </div>
        </div>

        {isRunning ? (
          <button
            type="button"
            onClick={onStop}
            className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded bg-ink text-panel font-sans text-label hover:opacity-90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ink focus-visible:ring-offset-1 transition-opacity shrink-0 cursor-pointer"
          >
            <Square className="w-3.5 h-3.5 fill-current" aria-hidden="true" />
            <span>Stop</span>
          </button>
        ) : (
          <button
            type="button"
            onClick={onSubmit}
            disabled={!question.trim()}
            className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded bg-cobalt text-on-cobalt font-sans text-label hover:bg-cobalt-hover disabled:opacity-45 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cobalt focus-visible:ring-offset-1 transition-colors shrink-0 cursor-pointer"
          >
            <span>Send</span>
            <ArrowRight className="w-4 h-4" aria-hidden="true" />
          </button>
        )}
      </div>

      {/* Composer Footer: 4 Modes + 3 Examples */}
      <div className="px-4 py-2.5 bg-panel-muted border-t border-border-hair rounded-b-md flex flex-wrap items-center justify-between gap-3">
        <div
          role="radiogroup"
          aria-label="RAG mode"
          className="inline-flex items-center border border-border-hair rounded bg-panel overflow-hidden divide-x divide-border-hair"
        >
          {RAG_MODES.map((item) => {
            const active = mode === item.id;
            return (
              <button
                key={item.id}
                type="button"
                role="radio"
                aria-checked={active}
                disabled={isRunning}
                onClick={() => onModeChange(item.id)}
                className={`px-3 py-1 font-sans text-label-xs transition-colors whitespace-nowrap cursor-pointer disabled:cursor-not-allowed ${
                  active
                    ? 'bg-cobalt text-on-cobalt'
                    : 'text-ink-secondary hover:bg-panel-muted hover:text-ink'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
          {EXAMPLE_QUERIES.map((example) => {
            const isSelected = question.trim() === example.question.trim();
            return (
              <button
                key={example.id}
                type="button"
                disabled={isRunning}
                onClick={() => onQuestionChange(example.question)}
                className={`font-sans text-label-xs underline-offset-4 transition-colors cursor-pointer disabled:opacity-50 ${
                  isSelected
                    ? 'text-cobalt font-medium underline'
                    : 'text-ink-secondary hover:text-cobalt hover:underline'
                }`}
              >
                {example.label}
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
}
