import { useCallback, useEffect, useRef, useState } from 'react';
import AnswerPanel from './components/AnswerPanel';
import AuditDrawer from './components/AuditDrawer';
import ExecutionTrace from './components/ExecutionTrace';
import Header from './components/Header';
import QueryComposer from './components/QueryComposer';
import SourcesPanel from './components/SourcesPanel';
import { EXAMPLE_QUERIES, fetchHealth, streamRagQuery } from './services/api';

const HISTORY_STORAGE_KEY = 'techqa_audit_history_v1';
const MAX_HISTORY_ITEMS = 50;

function loadSavedHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, MAX_HISTORY_ITEMS) : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [question, setQuestion] = useState(EXAMPLE_QUERIES[0].question);
  const [mode, setMode] = useState('agentic');
  const [health, setHealth] = useState(null);

  const [isRunning, setIsRunning] = useState(false);
  const [statusMessage, setStatusMessage] = useState('');
  const [steps, setSteps] = useState([]);
  const [liveElapsed, setLiveElapsed] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const [history, setHistory] = useState(loadSavedHistory);
  const [isAuditOpen, setIsAuditOpen] = useState(false);
  const [activeAuditId, setActiveAuditId] = useState(null);

  const [highlightedLabel, setHighlightedLabel] = useState(null);
  const [highlightNonce, setHighlightNonce] = useState(0);

  const abortRef = useRef(null);
  const stepStartRef = useRef(0);
  const timerRef = useRef(null);

  const stopStepTimer = useCallback(() => {
    if (timerRef.current !== null) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const startStepTimer = useCallback(() => {
    stopStepTimer();
    stepStartRef.current = performance.now();
    setLiveElapsed(0);
    timerRef.current = setInterval(() => {
      setLiveElapsed((performance.now() - stepStartRef.current) / 1000);
    }, 100);
  }, [stopStepTimer]);

  useEffect(() => {
    let cancelled = false;
    let pollTimeout = null;

    async function poll() {
      try {
        const data = await fetchHealth();
        if (cancelled) return;
        setHealth(data);
        if (!data.ready && !data.error) {
          pollTimeout = setTimeout(poll, data.loading ? 1800 : 4000);
        }
      } catch {
        if (cancelled) return;
        setHealth({ ready: false, loading: false, error: 'Server offline', db_ok: false });
        pollTimeout = setTimeout(poll, 4000);
      }
    }

    poll();
    return () => {
      cancelled = true;
      if (pollTimeout) clearTimeout(pollTimeout);
    };
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(history));
    } catch {
      // ignore storage quota errors
    }
  }, [history]);

  useEffect(() => {
    return () => {
      stopStepTimer();
      if (abortRef.current) abortRef.current.abort();
    };
  }, [stopStepTimer]);

  const handleModeChange = useCallback(
    (nextMode) => {
      if (isRunning || nextMode === mode) return;
      setMode(nextMode);
      setResult(null);
      setSteps([]);
      setError(null);
      setStatusMessage('');
      setHighlightedLabel(null);
      setActiveAuditId(null);
    },
    [isRunning, mode]
  );

  const handleSelectAudit = useCallback(
    (entry) => {
      if (isRunning) return;
      setMode(entry.mode);
      setQuestion(entry.question);
      setResult(entry.result);
      setSteps((entry.result?.steps || []).map((s) => ({ ...s, running: false })));
      setError(null);
      setStatusMessage('');
      setHighlightedLabel(null);
      setActiveAuditId(entry.id);
      setIsAuditOpen(false);
    },
    [isRunning]
  );

  const handleDeleteAudit = useCallback((entryId) => {
    setHistory((prev) => prev.filter((item) => item.id !== entryId));
    setActiveAuditId((curr) => (curr === entryId ? null : curr));
  }, []);

  const handleClearAudit = useCallback(() => {
    setHistory([]);
    setActiveAuditId(null);
  }, []);

  const handleHighlightCitation = useCallback((label) => {
    setHighlightedLabel(label);
    setHighlightNonce((n) => n + 1);
  }, []);

  const handleStop = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    stopStepTimer();
    setIsRunning(false);
    setStatusMessage('');
    setSteps((prev) => prev.filter((s) => !s.running));
  }, [stopStepTimer]);

  const handleSubmit = useCallback(async () => {
    const cleanQuestion = question.trim();
    if (!cleanQuestion || isRunning) return;

    if (abortRef.current) abortRef.current.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsRunning(true);
    setError(null);
    setResult(null);
    setSteps([]);
    setHighlightedLabel(null);
    setActiveAuditId(null);
    setStatusMessage(`Running ${mode.replace('_', ' ')} pipeline...`);

    const onEvent = (eventType, payload) => {
      if (eventType === 'status') {
        setStatusMessage(payload.message || 'Warming up models...');
        return;
      }

      if (eventType === 'step_started') {
        setStatusMessage('');
        setSteps((prev) => {
          const item = {
            index: payload.index,
            node: payload.node,
            title: payload.title,
            running: true,
            duration_s: 0,
            tone: 'cobalt',
            badge: null,
            sources: [],
            rewritten_query: null,
          };
          const idx = prev.findIndex((s) => s.index === payload.index);
          if (idx >= 0) {
            const copy = [...prev];
            copy[idx] = item;
            return copy;
          }
          return [...prev, item];
        });
        startStepTimer();
        return;
      }

      if (eventType === 'step_done') {
        stopStepTimer();
        setSteps((prev) => {
          const item = {
            index: payload.index,
            node: payload.node,
            title: payload.title,
            running: false,
            duration_s: payload.duration_s,
            tone: payload.tone || 'cobalt',
            badge: payload.badge || null,
            sources: Array.isArray(payload.sources) ? payload.sources : [],
            rewritten_query: payload.rewritten_query || null,
          };
          const idx = prev.findIndex((s) => s.index === payload.index);
          if (idx >= 0) {
            const copy = [...prev];
            copy[idx] = item;
            return copy;
          }
          return [...prev, item];
        });
        return;
      }

      if (eventType === 'complete') {
        stopStepTimer();
        setIsRunning(false);
        setStatusMessage('');
        const finishedSteps = Array.isArray(payload.steps)
          ? payload.steps.map((s) => ({ ...s, running: false }))
          : [];
        setSteps(finishedSteps);
        setResult(payload);
        setError(null);

        const entryId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
        const auditEntry = {
          id: entryId,
          timestamp: new Date().toISOString(),
          mode: payload.mode || mode,
          question: payload.question || cleanQuestion,
          result: payload,
        };
        setHistory((prev) => [auditEntry, ...prev].slice(0, MAX_HISTORY_ITEMS));
        setActiveAuditId(entryId);
        return;
      }

      if (eventType === 'error') {
        stopStepTimer();
        setIsRunning(false);
        setStatusMessage('');
        setSteps((prev) => prev.filter((s) => !s.running));
        setResult(null);
        setError(payload.error || 'Unknown backend error.');
      }
    };

    try {
      await streamRagQuery({
        question: cleanQuestion,
        mode,
        signal: controller.signal,
        onEvent,
      });
    } catch (err) {
      if (err && err.name !== 'AbortError') {
        stopStepTimer();
        setSteps((prev) => prev.filter((s) => !s.running));
        setResult(null);
        setError(err.message || 'Mất kết nối tới backend server.');
      }
    } finally {
      stopStepTimer();
      setIsRunning(false);
      setStatusMessage('');
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
    }
  }, [question, mode, isRunning, startStepTimer, stopStepTimer]);

  const contexts = result?.contexts || [];
  const scoreLabel = result?.score_label || 'Score';

  return (
    <div className="min-h-screen flex flex-col bg-ground">
      <Header
        health={health}
        auditCount={history.length}
        onOpenAudit={() => setIsAuditOpen(true)}
      />

      <main className="flex-1 w-full max-w-[1360px] mx-auto px-6 py-5 flex flex-col gap-5">
        <QueryComposer
          question={question}
          onQuestionChange={setQuestion}
          mode={mode}
          onModeChange={handleModeChange}
          isRunning={isRunning}
          onSubmit={handleSubmit}
          onStop={handleStop}
        />

        <div className="grid grid-cols-1 lg:grid-cols-5 gap-5 items-start">
          <div className="lg:col-span-3 flex flex-col gap-5">
            <AnswerPanel
              result={result}
              isRunning={isRunning}
              statusMessage={statusMessage}
              error={error}
              onCiteClick={handleHighlightCitation}
              onRetry={handleSubmit}
            />

            <ExecutionTrace
              steps={steps}
              mode={result?.mode || mode}
              isRunning={isRunning}
              liveElapsed={liveElapsed}
              onCiteClick={handleHighlightCitation}
            />
          </div>

          <SourcesPanel
            contexts={contexts}
            scoreLabel={scoreLabel}
            status={result?.status || null}
            isRunning={isRunning}
            highlightedLabel={highlightedLabel}
            highlightNonce={highlightNonce}
          />
        </div>
      </main>

      <AuditDrawer
        isOpen={isAuditOpen}
        onClose={() => setIsAuditOpen(false)}
        history={history}
        activeId={activeAuditId}
        onSelect={handleSelectAudit}
        onDelete={handleDeleteAudit}
        onClearAll={handleClearAudit}
      />
    </div>
  );
}
