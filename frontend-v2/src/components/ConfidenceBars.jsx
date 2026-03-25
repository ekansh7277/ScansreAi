import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';

const ORDER = ['glioma', 'meningioma', 'notumor', 'pituitary'];
const META  = {
  glioma:     { label: 'Glioma',      color: 'bg-cls-glioma',     text: 'text-cls-glioma'     },
  meningioma: { label: 'Meningioma',  color: 'bg-cls-meningioma', text: 'text-cls-meningioma' },
  notumor:    { label: 'No Tumor',    color: 'bg-cls-notumor',     text: 'text-cls-notumor'    },
  pituitary:  { label: 'Pituitary',   color: 'bg-cls-pituitary',  text: 'text-cls-pituitary'  },
};

function CountUp({ to, delay = 0 }) {
  const [v, setV] = useState(0);
  useEffect(() => {
    const t = setTimeout(() => {
      const s = performance.now();
      const run = (now) => {
        const p = Math.min((now - s) / 700, 1);
        setV(Math.round((1 - Math.pow(1 - p, 3)) * to));
        if (p < 1) requestAnimationFrame(run);
      };
      requestAnimationFrame(run);
    }, delay);
    return () => clearTimeout(t);
  }, [to, delay]);
  return <>{v}%</>;
}

export default function ConfidenceBars({ probabilities, prediction }) {
  return (
    <div className="space-y-2.5">
      {ORDER.map((cls, i) => {
        const m      = META[cls];
        const pct    = Math.round((probabilities[cls] || 0) * 100);
        const active = cls === prediction;
        return (
          <div
            key={cls}
            className={`flex items-center gap-3 px-3 py-2 rounded-lg transition-colors ${active ? 'bg-border/60' : ''}`}
          >
            <div className="flex items-center gap-2 w-28 flex-shrink-0">
              <span className={`w-2 h-2 rounded-full ${m.color} flex-shrink-0`} />
              <span className={`text-xs ${active ? `font-semibold ${m.text}` : 'text-muted'}`}>{m.label}</span>
            </div>
            <div className="flex-1 h-2 bg-border rounded-full overflow-hidden">
              <motion.div
                className={`h-full rounded-full ${active ? m.color : 'bg-border-light'}`}
                initial={{ width: 0 }}
                animate={{ width: `${pct}%` }}
                transition={{ duration: 0.85, ease: [0.4, 0, 0.2, 1], delay: 0.1 + i * 0.07 }}
              />
            </div>
            <span className={`w-9 text-right text-xs font-mono flex-shrink-0 ${active ? `font-bold ${m.text}` : 'text-dim'}`}>
              <CountUp to={pct} delay={(0.1 + i * 0.07) * 1000} />
            </span>
          </div>
        );
      })}
    </div>
  );
}
