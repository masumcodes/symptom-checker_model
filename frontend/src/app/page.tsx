'use client';

import { useState, useEffect, useRef, useCallback } from 'react';
import { createSession, sendMessage, fetchSymptoms, SymptomItem } from '@/lib/api';
import { ChatMessage, ChatResponse, DiagnosisResult } from '@/types/chat';

function SeverityBadge({ level, message }: { level: string; message: string }) {
  const styles: Record<string, string> = {
    high: 'bg-red-50 text-red-700 border-red-200',
    moderate: 'bg-amber-50 text-amber-700 border-amber-200',
    unknown: 'bg-gray-50 text-gray-600 border-gray-200',
  };
  return (
    <span className={`inline-block rounded-full px-3 py-1 text-xs font-medium border ${styles[level] ?? styles.unknown}`}>
      {message}
    </span>
  );
}

function ResultCard({ result, onNew }: { result: DiagnosisResult; onNew: () => void }) {
  return (
    <div className="rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">
      <div className="mb-5 flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-full bg-blue-50 text-blue-600">
          <svg className="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
          </svg>
        </div>
        <div>
          <h3 className="text-base font-semibold text-gray-900">Diagnosis Result</h3>
          <p className="text-xs text-gray-500">Based on your reported symptoms</p>
        </div>
      </div>

      <div className="mb-4 rounded-xl bg-gray-50 p-4">
        <p className="text-xs font-medium uppercase tracking-wider text-gray-500">Primary Condition</p>
        <p className="mt-1 text-lg font-bold text-gray-900">{result.primary_disease}</p>
        <p className="mt-2 text-sm leading-relaxed text-gray-600">{result.primary_description}</p>
      </div>

      {result.second_disease && (
        <div className="mb-4 rounded-xl bg-gray-50 p-4">
          <p className="text-xs font-medium uppercase tracking-wider text-gray-500">Also Consider</p>
          <p className="mt-1 text-base font-semibold text-gray-900">{result.second_disease}</p>
          <p className="mt-2 text-sm leading-relaxed text-gray-600">{result.second_description}</p>
        </div>
      )}

      <div className="mb-4 flex flex-wrap items-center gap-4">
        <div>
          <p className="text-xs font-medium text-gray-500">Severity</p>
          <SeverityBadge level={result.severity.level} message={result.severity.message} />
        </div>
        <div>
          <p className="text-xs font-medium text-gray-500">Confidence</p>
          <p className="text-sm font-medium text-gray-900">{Math.round(result.confidence * 100)}%</p>
        </div>
        <div>
          <p className="text-xs font-medium text-gray-500">Duration</p>
          <p className="text-sm font-medium text-gray-900">{result.days} day{result.days !== 1 ? 's' : ''}</p>
        </div>
      </div>

      {result.precautions.length > 0 && (
        <div className="mb-4">
          <p className="mb-2 text-xs font-medium uppercase tracking-wider text-gray-500">Precautions</p>
          <ul className="space-y-1.5">
            {result.precautions.map((p, i) => (
              <li key={i} className="flex items-start gap-2 text-sm text-gray-700">
                <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-blue-50 text-xs font-medium text-blue-600">{i + 1}</span>
                {p}
              </li>
            ))}
          </ul>
        </div>
      )}

      <button
        onClick={onNew}
        className="mt-2 w-full rounded-xl bg-gray-900 px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-gray-800"
      >
        Start New Consultation
      </button>
    </div>
  );
}

function SymptomDropdown({ symptoms, isOpen, query, highlightIdx, onSelect, onHover, listRef }: {
  symptoms: SymptomItem[];
  isOpen: boolean;
  query: string;
  highlightIdx: number;
  onSelect: (s: SymptomItem) => void;
  onHover: (idx: number) => void;
  listRef: React.RefObject<HTMLUListElement | null>;
}) {
  const filtered = query
    ? symptoms.filter((s) => s.label.toLowerCase().includes(query.toLowerCase()))
    : symptoms;

  if (!isOpen) return null;

  if (filtered.length === 0) {
    return (
      <div className="rounded-xl border border-gray-200 bg-white p-3.5 text-center text-sm text-gray-400 shadow-sm">
        No symptoms found
      </div>
    );
  }

  return (
    <ul
      ref={listRef}
      className="overflow-y-auto rounded-xl border border-gray-200 bg-white shadow-sm max-h-60"
    >
      {filtered.map((s, i) => (
        <li
          key={s.key}
          onMouseDown={() => onSelect(s)}
          onMouseEnter={() => onHover(i)}
          className={`cursor-pointer px-4 py-2.5 text-sm transition-colors ${
            i === highlightIdx
              ? 'bg-gray-100 text-gray-900'
              : 'text-gray-700 hover:bg-gray-50'
          }`}
        >
          {s.label}
        </li>
      ))}
    </ul>
  );
}

function BotMessage({ text }: { text: string }) {
  return (
    <div className="flex justify-start">
      <div className="max-w-[80%] rounded-2xl rounded-bl-sm bg-gray-100 px-4 py-3 text-sm leading-relaxed text-gray-800">
        {text}
      </div>
    </div>
  );
}

function UserMessage({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[80%] rounded-2xl rounded-br-sm bg-gray-900 px-4 py-3 text-sm leading-relaxed text-white">
        {text}
      </div>
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="flex justify-start">
      <div className="rounded-2xl rounded-bl-sm bg-gray-100 px-4 py-3.5">
        <div className="flex gap-1.5">
          <span className="h-2 w-2 rounded-full bg-gray-400 animate-bounce" style={{ animationDelay: '0ms' }} />
          <span className="h-2 w-2 rounded-full bg-gray-400 animate-bounce" style={{ animationDelay: '150ms' }} />
          <span className="h-2 w-2 rounded-full bg-gray-400 animate-bounce" style={{ animationDelay: '300ms' }} />
        </div>
      </div>
    </div>
  );
}

type InputMode = 'name' | 'symptom' | 'days' | 'yesno' | 'text' | 'disabled';

export default function Home() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [diagnosisResult, setDiagnosisResult] = useState<DiagnosisResult | null>(null);
  const [inputMode, setInputMode] = useState<InputMode>('name');
  const [symptoms, setSymptoms] = useState<SymptomItem[]>([]);
  const [textInput, setTextInput] = useState('');
  const [lastBotType, setLastBotType] = useState<string>('message');
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const [symptomQuery, setSymptomQuery] = useState('');
  const [symptomOpen, setSymptomOpen] = useState(false);
  const [symptomHighlight, setSymptomHighlight] = useState(0);
  const symptomListRef = useRef<HTMLUListElement>(null);

  useEffect(() => {
    scrollToBottom();
  }, [messages, loading]);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    loadSymptoms();
    initSession();
  }, []);

  useEffect(() => {
    setSymptomHighlight(0);
  }, [symptomQuery]);

  useEffect(() => {
    if (symptomOpen && symptomListRef.current && symptomHighlight >= 0) {
      const item = symptomListRef.current.children[symptomHighlight] as HTMLLIElement;
      item?.scrollIntoView({ block: 'nearest' });
    }
  }, [symptomHighlight, symptomOpen]);

  const loadSymptoms = async () => {
    try {
      const res = await fetchSymptoms();
      setSymptoms(res.symptoms);
    } catch {
      // symptoms will be empty, fallback to text input
    }
  };

  const initSession = async () => {
    try {
      setLoading(true);
      setError(null);
      setDiagnosisResult(null);
      setMessages([]);
      setInputMode('name');
      const res = await createSession();
      setSessionId(res.session_id);
      addBotMessages(res);
      updateUIState(res);
    } catch {
      setError('Failed to connect to the server. Make sure the backend is running on port 8000.');
    } finally {
      setLoading(false);
    }
  };

  const addBotMessages = (res: ChatResponse) => {
    setLastBotType(res.type);
    const newMessages: ChatMessage[] = res.messages.map((text, i) => ({
      id: `${Date.now()}-${i}`,
      role: 'bot',
      text,
    }));
    setMessages((prev) => [...prev, ...newMessages]);
  };

  const updateUIState = (res: ChatResponse) => {
    if (res.type === 'result' && res.result) {
      setDiagnosisResult(res.result);
      setInputMode('disabled');
    } else if (res.type === 'yesno') {
      setInputMode('yesno');
    } else {
      const lastMsg = res.messages[res.messages.length - 1] ?? '';
      if (lastMsg.toLowerCase().includes('select the main symptom') || lastMsg.toLowerCase().includes('select from the dropdown')) {
        setInputMode('symptom');
      } else if (lastMsg.toLowerCase().includes('how many days') || lastMsg.toLowerCase().includes('number of days')) {
        setInputMode('days');
      } else if (lastMsg.toLowerCase().includes('your name')) {
        setInputMode('name');
      } else {
        setInputMode('text');
      }
    }
  };

  const handleSend = async (text: string) => {
    if (!sessionId || !text.trim() || loading) return;

    const userMsg: ChatMessage = {
      id: Date.now().toString(),
      role: 'user',
      text: text.trim(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setTextInput('');

    try {
      setLoading(true);
      setError(null);
      const res = await sendMessage(sessionId, text.trim());
      addBotMessages(res);
      updateUIState(res);
    } catch {
      setError('Failed to send message. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const handleSymptomSelect = (s: SymptomItem) => {
    setSymptomQuery('');
    setSymptomOpen(false);
    handleSend(s.key);
  };

  const filteredSymptoms = symptomQuery
    ? symptoms.filter((s) => s.label.toLowerCase().includes(symptomQuery.toLowerCase()))
    : symptoms;

  const handleSymptomKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setSymptomHighlight((i) => Math.min(i + 1, filteredSymptoms.length - 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setSymptomHighlight((i) => Math.max(i - 1, 0));
    } else if (e.key === 'Enter' && symptomOpen && filteredSymptoms[symptomHighlight]) {
      e.preventDefault();
      handleSymptomSelect(filteredSymptoms[symptomHighlight]);
    } else if (e.key === 'Escape') {
      setSymptomOpen(false);
    }
  };

  const handleYesNo = (answer: string) => {
    handleSend(answer);
  };

  const handleTextKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend(textInput);
    }
  };

  const handleNewConsultation = () => {
    setSessionId(null);
    setDiagnosisResult(null);
    setMessages([]);
    setError(null);
    setInputMode('name');
    setTextInput('');
    setLastBotType('message');
    initSession();
  };

  const showResult = diagnosisResult && lastBotType === 'result';

  return (
    <div className="flex h-screen flex-col bg-white">
      <header className="border-b border-gray-100 px-4 py-3.5">
        <div className="mx-auto flex max-w-2xl items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gray-900 text-white">
            <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M4.318 6.318a4.5 4.5 0 000 6.364L12 20.364l7.682-7.682a4.5 4.5 0 00-6.364-6.364L12 7.636l-1.318-1.318a4.5 4.5 0 00-6.364 0z" />
            </svg>
          </div>
          <div>
            <h1 className="text-sm font-semibold text-gray-900">Symptom Checker</h1>
            <p className="text-xs text-gray-500">AI-powered health assistant</p>
          </div>
          {sessionId && (
            <button
              onClick={handleNewConsultation}
              className="ml-auto rounded-lg border border-gray-200 px-3 py-1.5 text-xs font-medium text-gray-600 transition-colors hover:bg-gray-50"
            >
              New
            </button>
          )}
        </div>
      </header>

      <main className="flex-1 overflow-y-auto px-4 py-5">
        <div className="mx-auto max-w-2xl space-y-3.5">
          {messages.map((msg) =>
            msg.role === 'user' ? <UserMessage key={msg.id} text={msg.text} /> : <BotMessage key={msg.id} text={msg.text} />
          )}

          {inputMode === 'symptom' && !showResult && (
            <SymptomDropdown
              symptoms={symptoms}
              isOpen={symptomOpen}
              query={symptomQuery}
              highlightIdx={symptomHighlight}
              onSelect={handleSymptomSelect}
              onHover={setSymptomHighlight}
              listRef={symptomListRef}
            />
          )}

          {loading && <TypingIndicator />}

          {error && (
            <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
              <div className="flex items-start gap-2">
                <svg className="mt-0.5 h-4 w-4 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
                <div>
                  <p className="font-medium text-red-800">Connection Error</p>
                  <p className="mt-0.5 text-red-600">{error}</p>
                  <button onClick={handleNewConsultation} className="mt-2 text-sm font-medium text-red-700 underline hover:no-underline">
                    Try again
                  </button>
                </div>
              </div>
            </div>
          )}

          {showResult && <ResultCard result={diagnosisResult} onNew={handleNewConsultation} />}

          <div ref={messagesEndRef} />
        </div>
      </main>

      <footer className="border-t border-gray-100 bg-white px-4 py-3.5">
        <div className="mx-auto max-w-2xl">
          {inputMode === 'symptom' && !showResult && (
            <div className="relative">
              <input
                type="text"
                value={symptomQuery}
                onChange={(e) => { setSymptomQuery(e.target.value); setSymptomOpen(true); }}
                onFocus={() => setSymptomOpen(true)}
                onBlur={() => setTimeout(() => setSymptomOpen(false), 200)}
                onKeyDown={handleSymptomKeyDown}
                placeholder="Search for a symptom..."
                className="w-full rounded-xl border border-gray-200 bg-white px-4 py-3 pr-11 text-sm text-gray-900 placeholder-gray-400 transition-colors focus:border-gray-400 focus:outline-none focus:ring-0"
              />
              <svg className="pointer-events-none absolute right-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-gray-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
              </svg>
            </div>
          )}

          {inputMode === 'yesno' && !showResult && (
            <div className="flex gap-2.5">
              <button
                onClick={() => handleYesNo('Yes')}
                disabled={loading}
                className="flex flex-1 items-center justify-center gap-2 rounded-xl border border-gray-200 bg-white px-4 py-3 text-sm font-medium text-gray-700 transition-colors hover:bg-gray-50 disabled:opacity-50"
              >
                <svg className="h-4 w-4 text-gray-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
                </svg>
                Yes
              </button>
              <button
                onClick={() => handleYesNo('No')}
                disabled={loading}
                className="flex flex-1 items-center justify-center gap-2 rounded-xl border border-gray-200 bg-white px-4 py-3 text-sm font-medium text-gray-700 transition-colors hover:bg-gray-50 disabled:opacity-50"
              >
                <svg className="h-4 w-4 text-gray-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
                </svg>
                No
              </button>
            </div>
          )}

          {(inputMode === 'name' || inputMode === 'days' || inputMode === 'text') && !showResult && (
            <div className="flex gap-2.5">
              <input
                type={inputMode === 'days' ? 'number' : 'text'}
                value={textInput}
                onChange={(e) => setTextInput(e.target.value)}
                onKeyDown={handleTextKeyDown}
                placeholder={inputMode === 'name' ? 'Type your name...' : inputMode === 'days' ? 'How many days?' : 'Type a message...'}
                disabled={loading}
                min={1}
                className="flex-1 rounded-xl border border-gray-200 bg-white px-4 py-3 text-sm text-gray-900 placeholder-gray-400 transition-colors focus:border-gray-400 focus:outline-none focus:ring-0 disabled:opacity-50"
              />
              <button
                onClick={() => handleSend(textInput)}
                disabled={loading || !textInput.trim()}
                className="flex items-center justify-center gap-2 rounded-xl bg-gray-900 px-5 py-3 text-sm font-medium text-white transition-colors hover:bg-gray-800 disabled:opacity-50"
              >
                Send
              </button>
            </div>
          )}

          {showResult && (
            <p className="text-center text-xs text-gray-400">
              Consultation complete. Start a new one above.
            </p>
          )}
        </div>
      </footer>
    </div>
  );
}
