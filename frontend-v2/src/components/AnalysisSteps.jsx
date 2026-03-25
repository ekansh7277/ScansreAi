import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';

const STEPS = [
  { label: 'Upload received',     ms: 400  },
  { label: 'Preprocessing image', ms: 900  },
  { label: 'Feature extraction',  ms: 1400 },
  { label: 'Running prediction',  ms: 500  },
];

export default function AnalysisSteps() {
  const [active, setActive] = useState(0);

  useEffect(() => {
    let i = 0;
    function tick() {
      if (i >= STEPS.length - 1) return;
      setTimeout(() => { i++; setActive(i); tick(); }, STEPS[i].ms);
    }
    tick();
  }, []);

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}
      className="bg-panel border border-border rounded-xl p-6 space-y-6 shadow-panel"
    >
      {/* MRI scan animation */}
      <div className="flex items-center gap-5">
        <div className="relative w-16 h-16 flex-shrink-0 rounded-xl bg-card border border-border overflow-hidden">
          <div className="absolute inset-0 flex items-center justify-center text-2xl opacity-40">🧠</div>
          <div
            className="absolute left-0 right-0 h-px bg-brand/60 animate-scan"
            style={{ boxShadow: '0 0 6px rgba(79,126,248,0.6)' }}
          />
        </div>
        <div>
          <p className="text-sm font-semibold text-text">Analyzing MRI Scan</p>
          <p className="text-xs text-muted mt-0.5">EfficientNetB0 · Deep feature extraction in progress</p>
        </div>
      </div>

      {/* Steps */}
      <div className="space-y-2">
        {STEPS.map((step, i) => {
          const done    = i < active;
          const current = i === active;
          return (
            <motion.div
              key={i}
              initial={{ opacity: 0, x: -6 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.07 }}
              className={`flex items-center gap-3 px-3 py-2.5 rounded-lg transition-all duration-300
                ${current ? 'bg-brand/8 border border-brand/15' : 'border border-transparent'}`}
            >
              <div className={`w-5 h-5 rounded-full flex items-center justify-center flex-shrink-0 transition-all duration-300
                ${done ? 'bg-risk-low' : current ? 'bg-brand' : 'bg-border'}`}>
                {done ? (
                  <svg className="w-3 h-3 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={3}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M4.5 12.75l6 6 9-13.5" />
                  </svg>
                ) : current ? (
                  <span className="w-2 h-2 rounded-full bg-white animate-pulse-s block" />
                ) : null}
              </div>
              <span className={`text-sm transition-colors duration-300
                ${done ? 'text-dim line-through' : current ? 'text-text font-medium' : 'text-border-light'}`}>
                {step.label}
              </span>
              {current && (
                <span className="ml-auto text-xs text-brand font-medium animate-pulse-s">Processing…</span>
              )}
            </motion.div>
          );
        })}
      </div>
    </motion.div>
  );
}
