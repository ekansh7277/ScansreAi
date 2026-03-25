import { motion } from 'framer-motion';

const STATS = [
  { v: '92.9%', l: 'Test Accuracy',   s: '1,600 held-out scans' },
  { v: '4',     l: 'Tumor Classes',   s: 'glioma · meningioma · pituitary · none' },
  { v: '<1s',   l: 'Inference Time',  s: 'CPU-only, no GPU required' },
  { v: '5,712', l: 'Training Scans',  s: 'augmented MRI dataset' },
];

const CLASSES = [
  { name: 'Glioma',      dot: 'bg-cls-glioma',     risk: 'High',   rc: 'text-risk-high',   acc: '79.5%', desc: 'Malignant glial cell tumor. WHO Grade II–IV.' },
  { name: 'Meningioma',  dot: 'bg-cls-meningioma', risk: 'Medium', rc: 'text-risk-medium', acc: '93.8%', desc: 'Arises from meninges. Usually benign, slow-growing.' },
  { name: 'No Tumor',    dot: 'bg-cls-notumor',    risk: 'Low',    rc: 'text-risk-low',    acc: '99.0%', desc: 'No intracranial neoplasm detected.' },
  { name: 'Pituitary',   dot: 'bg-cls-pituitary',  risk: 'Medium', rc: 'text-risk-medium', acc: '99.5%', desc: 'Pituitary adenoma. May affect hormones and vision.' },
];

const stagger = { hidden: {}, show: { transition: { staggerChildren: 0.08 } } };
const item    = { hidden: { opacity: 0, y: 14 }, show: { opacity: 1, y: 0, transition: { duration: 0.4 } } };

export default function HomePage({ onStart }) {
  return (
    <div className="max-w-5xl mx-auto px-6 py-16 space-y-20">

      {/* Hero */}
      <motion.section
        variants={stagger} initial="hidden" animate="show"
        className="text-center space-y-6"
      >
        <motion.div variants={item} className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-card border border-border text-xs text-muted">
          <span className="w-1.5 h-1.5 rounded-full bg-brand inline-block" />
          Research Preview · EfficientNetB0 · v1.0
        </motion.div>

        <motion.h1 variants={item} className="text-5xl sm:text-6xl font-extrabold text-text tracking-tight leading-none">
          Brain Tumor<br />
          <span className="text-brand">Classification System</span>
        </motion.h1>

        <motion.p variants={item} className="text-base text-muted max-w-xl mx-auto leading-relaxed">
          AI-assisted MRI analysis for glioma, meningioma, pituitary tumor, and no-tumor classification.
          Built on EfficientNetB0 with two-phase transfer learning — 92.9% test accuracy.
        </motion.p>

        <motion.div variants={item} className="flex items-center justify-center gap-3">
          <button
            onClick={onStart}
            className="px-7 py-2.5 bg-brand hover:bg-brand-hover text-white text-sm font-semibold rounded-lg transition-colors"
          >
            Start Diagnosis
          </button>
          <span className="text-xs text-dim border border-border rounded-lg px-4 py-2.5">
            EfficientNetB0 · 92.9% accuracy
          </span>
        </motion.div>

        <motion.p variants={item} className="text-xs text-dim">
          ⚠ Not a certified medical device. For research and educational use only.
        </motion.p>
      </motion.section>

      {/* Stats */}
      <motion.section
        variants={stagger} initial="hidden" whileInView="show" viewport={{ once: true }}
        className="grid grid-cols-2 sm:grid-cols-4 gap-4"
      >
        {STATS.map(({ v, l, s }) => (
          <motion.div key={l} variants={item} className="bg-panel border border-border rounded-xl p-5 text-center space-y-1 shadow-card">
            <p className="text-2xl font-black text-text font-mono">{v}</p>
            <p className="text-xs font-semibold text-muted">{l}</p>
            <p className="text-xs text-dim leading-snug">{s}</p>
          </motion.div>
        ))}
      </motion.section>

      {/* Detectable classes */}
      <motion.section
        variants={stagger} initial="hidden" whileInView="show" viewport={{ once: true }}
        className="space-y-4"
      >
        <motion.p variants={item} className="text-xs font-bold text-dim uppercase tracking-widest">Detectable Conditions</motion.p>
        <div className="grid sm:grid-cols-2 gap-3">
          {CLASSES.map(({ name, dot, risk, rc, acc, desc }) => (
            <motion.div key={name} variants={item} className="bg-panel border border-border rounded-xl p-4 flex items-start gap-3 shadow-card">
              <span className={`w-2.5 h-2.5 rounded-full ${dot} mt-1 flex-shrink-0`} />
              <div className="flex-1 min-w-0">
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span className="text-sm font-semibold text-text">{name}</span>
                  <div className="flex items-center gap-2 flex-shrink-0">
                    <span className="text-xs text-dim font-mono">{acc}</span>
                    <span className={`text-xs font-semibold ${rc}`}>{risk}</span>
                  </div>
                </div>
                <p className="text-xs text-muted leading-snug">{desc}</p>
              </div>
            </motion.div>
          ))}
        </div>
      </motion.section>

    </div>
  );
}
