import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import axios from 'axios';
import UploadBox from './UploadBox';
import AnalysisSteps from './AnalysisSteps';
import DiagnosisReport from './DiagnosisReport';

const API_URL = 'http://localhost:8000/predict';

const MOCK = {
  prediction: 'glioma',
  confidence: 0.9209,
  probabilities: { glioma: 0.9209, meningioma: 0.0058, notumor: 0.0001, pituitary: 0.0732 },
};

const CLASSES = [
  { name: 'Glioma',     dot: 'bg-cls-glioma',     risk: 'High',   rc: 'text-risk-high'   },
  { name: 'Meningioma', dot: 'bg-cls-meningioma', risk: 'Medium', rc: 'text-risk-medium' },
  { name: 'No Tumor',   dot: 'bg-cls-notumor',    risk: 'Low',    rc: 'text-risk-low'    },
  { name: 'Pituitary',  dot: 'bg-cls-pituitary',  risk: 'Medium', rc: 'text-risk-medium' },
];

export default function DiagnosePage() {
  const [file,    setFile]    = useState(null);
  const [loading, setLoading] = useState(false);
  const [result,  setResult]  = useState(null);
  const [error,   setError]   = useState('');

  function reset() { setFile(null); setResult(null); setError(''); }

  async function analyze() {
    if (!file) return;
    setLoading(true); setResult(null); setError('');
    try {
      const fd = new FormData();
      fd.append('file', file);
      const { data } = await axios.post(API_URL, fd);
      setResult({ ...data, _file: file });
    } catch (err) {
      const msg = err?.response?.data?.detail || err.message || 'Unknown error';
      setError(msg.toLowerCase().includes('network') || msg.includes('ECONNREFUSED')
        ? 'Cannot reach API at http://localhost:8000. Make sure the server is running.'
        : msg);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="max-w-6xl mx-auto px-6 py-8">
      <div className="mb-6">
        <h1 className="text-lg font-bold text-text">MRI Analysis</h1>
        <p className="text-xs text-muted mt-0.5">Upload a brain MRI scan to receive an AI-generated diagnosis report</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[360px_1fr] gap-5 items-start">

        {/* ── Left: upload panel ── */}
        <div className="space-y-4">
          <div className="bg-panel border border-border rounded-xl p-5 space-y-4 shadow-card">
            <div className="flex items-center justify-between">
              <p className="text-xs font-bold text-dim uppercase tracking-widest">Upload Scan</p>
              {file && !loading && (
                <button onClick={reset} className="text-xs text-muted hover:text-risk-high transition-colors">Clear</button>
              )}
            </div>

            <UploadBox file={file} onFile={setFile} onClear={reset} disabled={loading} />

            <motion.button
              whileHover={{ scale: file && !loading ? 1.01 : 1 }}
              whileTap={{ scale: file && !loading ? 0.99 : 1 }}
              onClick={analyze}
              disabled={!file || loading}
              className="w-full py-2.5 rounded-lg bg-brand hover:bg-brand-hover text-white text-sm font-semibold
                disabled:opacity-30 disabled:cursor-not-allowed transition-colors flex items-center justify-center gap-2"
            >
              {loading ? (
                <>
                  <motion.svg
                    animate={{ rotate: 360 }} transition={{ repeat: Infinity, duration: 0.75, ease: 'linear' }}
                    className="w-4 h-4" fill="none" viewBox="0 0 24 24"
                  >
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8z" />
                  </motion.svg>
                  Analyzing…
                </>
              ) : 'Run Analysis'}
            </motion.button>

            <button
              onClick={() => setResult({ ...MOCK, _file: file })}
              className="w-full py-2 rounded-lg border border-border text-xs text-dim hover:text-muted hover:border-border-light transition-colors"
            >
              Load mock result (no API needed)
            </button>
          </div>

          {/* Class reference */}
          <div className="bg-panel border border-border rounded-xl p-5 space-y-3 shadow-card">
            <p className="text-xs font-bold text-dim uppercase tracking-widest">Detectable Classes</p>
            {CLASSES.map(({ name, dot, risk, rc }) => (
              <div key={name} className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className={`w-2 h-2 rounded-full ${dot}`} />
                  <span className="text-sm text-text-soft">{name}</span>
                </div>
                <span className={`text-xs font-semibold ${rc}`}>{risk}</span>
              </div>
            ))}
          </div>
        </div>

        {/* ── Right: result area ── */}
        <AnimatePresence mode="wait">
          {loading && <AnalysisSteps key="steps" />}

          {!loading && error && (
            <motion.div
              key="error"
              initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
              className="bg-panel border border-red-900/40 rounded-xl p-5 shadow-card"
            >
              <div className="flex items-start gap-3">
                <svg className="w-4 h-4 text-risk-high flex-shrink-0 mt-0.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z" />
                </svg>
                <div>
                  <p className="text-sm font-semibold text-risk-high">Analysis Failed</p>
                  <p className="text-xs text-muted mt-1">{error}</p>
                </div>
              </div>
            </motion.div>
          )}

          {!loading && result && (
            <DiagnosisReport key="report" result={result} onReset={reset} />
          )}

          {!loading && !result && !error && (
            <motion.div
              key="empty"
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="bg-panel border border-dashed border-border rounded-xl h-72 flex flex-col items-center justify-center gap-3 text-center px-8 shadow-card"
            >
              <div className="w-12 h-12 rounded-xl bg-card border border-border flex items-center justify-center">
                <svg className="w-6 h-6 text-dim" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M9.75 3.104v5.714a2.25 2.25 0 01-.659 1.591L5 14.5M9.75 3.104c-.251.023-.501.05-.75.082m.75-.082a24.301 24.301 0 014.5 0m0 0v5.714c0 .597.237 1.17.659 1.591L19.8 15.3M14.25 3.104c.251.023.501.05.75.082M19.8 15.3l-1.57.393A9.065 9.065 0 0112 15a9.065 9.065 0 00-6.23-.693L5 14.5m14.8.8l1.402 1.402c1.232 1.232.65 3.318-1.067 3.611A48.309 48.309 0 0112 21c-2.773 0-5.491-.235-8.135-.687-1.718-.293-2.3-2.379-1.067-3.61L5 14.5" />
                </svg>
              </div>
              <div>
                <p className="text-sm font-medium text-text">Awaiting scan</p>
                <p className="text-xs text-muted mt-1 leading-relaxed">
                  Upload an MRI image and click <span className="text-brand">Run Analysis</span>
                </p>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
