import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import HomePage from './components/HomePage';
import DiagnosePage from './components/DiagnosePage';

export default function App() {
  const [page, setPage] = useState('home');

  return (
    <div className="min-h-screen bg-bg flex flex-col">

      {/* ── Nav ── */}
      <header className="bg-panel border-b border-border sticky top-0 z-50">
        <div className="max-w-6xl mx-auto px-6 flex items-center justify-between" style={{ height: 52 }}>
          <button onClick={() => setPage('home')} className="flex items-center gap-2.5">
            <div className="w-6 h-6 rounded-md bg-brand flex items-center justify-center">
              <svg className="w-3.5 h-3.5 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M9.75 3.104v5.714a2.25 2.25 0 01-.659 1.591L5 14.5M9.75 3.104c-.251.023-.501.05-.75.082m.75-.082a24.301 24.301 0 014.5 0m0 0v5.714c0 .597.237 1.17.659 1.591L19.8 15.3M14.25 3.104c.251.023.501.05.75.082M19.8 15.3l-1.57.393A9.065 9.065 0 0112 15a9.065 9.065 0 00-6.23-.693L5 14.5m14.8.8l1.402 1.402c1.232 1.232.65 3.318-1.067 3.611A48.309 48.309 0 0112 21c-2.773 0-5.491-.235-8.135-.687-1.718-.293-2.3-2.379-1.067-3.61L5 14.5" />
              </svg>
            </div>
            <span className="text-sm font-bold text-text tracking-tight">
              ScanSure<span className="text-brand">AI</span>
            </span>
          </button>

          <nav className="flex items-center gap-1">
            {[['home', 'Home'], ['diagnose', 'Diagnose']].map(([key, label]) => (
              <button
                key={key}
                onClick={() => setPage(key)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors
                  ${page === key ? 'bg-card text-text' : 'text-muted hover:text-text hover:bg-card/50'}`}
              >
                {label}
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-2 text-xs text-dim">
            <span className="w-1.5 h-1.5 rounded-full bg-risk-low animate-pulse-s inline-block" />
            API Online
          </div>
        </div>
      </header>

      {/* ── Pages ── */}
      <main className="flex-1">
        <AnimatePresence mode="wait">
          <motion.div
            key={page}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.25 }}
          >
            {page === 'home'     && <HomePage    onStart={() => setPage('diagnose')} />}
            {page === 'diagnose' && <DiagnosePage />}
          </motion.div>
        </AnimatePresence>
      </main>

      {/* ── Footer ── */}
      <footer className="border-t border-border py-5 text-center">
        <p className="text-xs text-dim">
          ScanSureAI · Research Preview · Not a certified medical device ·{' '}
          <span className="text-muted">For educational use only</span>
        </p>
      </footer>
    </div>
  );
}
