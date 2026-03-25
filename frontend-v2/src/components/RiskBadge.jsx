const STYLES = {
  high:   { wrap: 'bg-red-950/50 border-red-900/60 text-risk-high',   dot: 'bg-risk-high'   },
  medium: { wrap: 'bg-amber-950/50 border-amber-900/60 text-risk-medium', dot: 'bg-risk-medium' },
  low:    { wrap: 'bg-green-950/50 border-green-900/60 text-risk-low', dot: 'bg-risk-low'    },
};

export default function RiskBadge({ level }) {
  const s = STYLES[level] || STYLES.low;
  const label = { high: 'High Risk', medium: 'Moderate Risk', low: 'Low Risk' }[level];
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs font-semibold ${s.wrap}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${s.dot}`} />
      {label}
    </span>
  );
}
