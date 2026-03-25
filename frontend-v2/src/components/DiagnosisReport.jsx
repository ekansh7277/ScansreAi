import { useEffect, useRef, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import axios from 'axios';
import RiskBadge from './RiskBadge';
import ConfidenceBars from './ConfidenceBars';

const GRADCAM_URL = 'http://localhost:8000/gradcam';

// ── GradCAMPanel ─────────────────────────────────────────────────────────────
function GradCAMPanel({ file }) {
  const [state,   setState]  = useState('idle');  // idle | loading | done | error
  const [data,    setData]   = useState(null);     // { heatmap, overlay }
  const [errMsg,  setErrMsg] = useState('');
  const [view,    setView]   = useState('overlay'); // overlay | heatmap

  async function generate() {
    if (!file) { setErrMsg('No image file available.'); setState('error'); return; }
    setState('loading'); setErrMsg('');
    try {
      const fd = new FormData();
      fd.append('file', file);
      const { data: res } = await axios.post(GRADCAM_URL, fd);
      setData({ heatmap: res.heatmap, overlay: res.overlay });
      setState('done');
    } catch (e) {
      setErrMsg(e?.response?.data?.detail || e.message || 'Failed to generate heatmap');
      setState('error');
    }
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <p className="text-xs font-bold text-dim uppercase tracking-widest">Grad-CAM Saliency Map</p>
        <div className="flex items-center gap-2">
          {state === 'done' && (
            <>
              {['overlay', 'heatmap'].map(v => (
                <button key={v} onClick={() => setView(v)}
                  className={`text-xs px-2 py-0.5 rounded transition-colors ${
                    view === v ? 'bg-brand text-white' : 'text-muted hover:text-text'
                  }`}>
                  {v.charAt(0).toUpperCase() + v.slice(1)}
                </button>
              ))}
              <button onClick={() => { setState('idle'); setData(null); }}
                className="text-xs text-dim hover:text-muted transition-colors ml-1">Reset</button>
            </>
          )}
          {state === 'idle' && (
            <button onClick={generate}
              className="text-xs text-brand hover:text-blue-300 font-semibold transition-colors">
              Generate
            </button>
          )}
        </div>
      </div>

      {state === 'loading' && (
        <div className="h-48 bg-card border border-border rounded-lg flex items-center justify-center gap-2 text-xs text-muted">
          <motion.svg animate={{ rotate: 360 }} transition={{ repeat: Infinity, duration: 0.8, ease: 'linear' }}
            className="w-4 h-4" fill="none" viewBox="0 0 24 24">
            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
            <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8z" />
          </motion.svg>
          Computing Grad-CAM…
        </div>
      )}

      {state === 'error' && (
        <p className="text-xs text-risk-high bg-red-950/30 border border-red-900/40 rounded-lg px-3 py-2.5">
          {errMsg}
        </p>
      )}

      {state === 'done' && data && (
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="space-y-2">
          <img
            src={`data:image/png;base64,${view === 'overlay' ? data.overlay : data.heatmap}`}
            alt={`Grad-CAM ${view}`}
            className="w-full rounded-lg border border-border bg-black"
          />
          <p className="text-xs text-dim text-center">
            {view === 'overlay'
              ? 'Overlay: MRI + activation heatmap · Red = high activation'
              : 'Pure heatmap · Red = high activation · Blue = low activation'}
          </p>
        </motion.div>
      )}

      {state === 'idle' && (
        <div className="border border-dashed border-border rounded-lg p-4 text-center space-y-1">
          <p className="text-xs text-muted">Click <span className="text-brand font-semibold">Generate</span> to compute the saliency map</p>
          <p className="text-xs text-dim">Highlights regions that influenced the model's prediction</p>
        </div>
      )}
    </div>
  );
}

const INFO = {
  glioma: {
    risk: 'high',
    headline: 'Glioma Detected',
    accentBorder: 'border-l-risk-high',
    description: 'Glioma is a malignant tumor originating in the glial cells of the brain or spinal cord. It encompasses a spectrum from low-grade (WHO Grade II) to highly aggressive glioblastoma multiforme (WHO Grade IV).',
    explanation: 'The model identified features consistent with glioma: irregular infiltrative margins, heterogeneous signal intensity, and peritumoral edema — hallmarks of glial cell proliferation and tissue infiltration.',
    recommendation: 'Urgent referral to neuro-oncology is advised. Recommended next steps: contrast-enhanced MRI, stereotactic biopsy for histological grading, and multidisciplinary tumor board review.',
    features: ['Irregular, infiltrative margins', 'Heterogeneous signal intensity', 'Peritumoral edema present', 'Mass effect on adjacent structures'],
  },
  meningioma: {
    risk: 'medium',
    headline: 'Meningioma Detected',
    accentBorder: 'border-l-risk-medium',
    description: 'Meningioma arises from the arachnoid cap cells of the meninges. The majority are benign (WHO Grade I) and slow-growing, though atypical and malignant variants exist.',
    explanation: 'The model detected an extra-axial lesion with features consistent with meningioma: well-defined margins, dural attachment pattern, and homogeneous signal characteristics typical of meningothelial origin.',
    recommendation: 'Neurosurgical consultation recommended. Serial MRI monitoring (6–12 months) for small asymptomatic lesions. Surgical resection or stereotactic radiosurgery for symptomatic or enlarging lesions.',
    features: ['Extra-axial location', 'Dural tail sign', 'Well-defined margins', 'Homogeneous enhancement pattern'],
  },
  notumor: {
    risk: 'low',
    headline: 'No Tumor Detected',
    accentBorder: 'border-l-risk-low',
    description: 'No evidence of intracranial neoplasm was detected in this MRI scan. Brain parenchyma appears within normal limits based on the AI analysis.',
    explanation: 'No features indicative of tumor pathology were identified. Signal intensity, structural symmetry, and tissue characteristics are consistent with normal brain parenchyma.',
    recommendation: 'No immediate intervention indicated. Continue routine clinical follow-up as appropriate. Consult a physician if neurological symptoms persist or worsen.',
    features: ['Normal parenchymal signal', 'No mass effect detected', 'No abnormal enhancement', 'Symmetric brain structures'],
  },
  pituitary: {
    risk: 'medium',
    headline: 'Pituitary Tumor Detected',
    accentBorder: 'border-l-risk-medium',
    description: 'Pituitary adenoma is a benign tumor of the anterior pituitary gland. Classified as microadenoma (<10 mm) or macroadenoma (≥10 mm). May be functioning or non-functioning.',
    explanation: 'The model identified a sellar or suprasellar lesion with imaging characteristics consistent with pituitary adenoma, including location, signal behavior, and potential involvement of adjacent structures.',
    recommendation: 'Endocrinology and neurosurgery consultation advised. Recommended workup: full hormonal panel, formal visual field testing, and dedicated pituitary MRI protocol with dynamic contrast.',
    features: ['Sellar / suprasellar location', 'Possible optic chiasm compression', 'Cavernous sinus involvement', 'Hormonal dysregulation potential'],
  },
};

function CountUp({ to, duration = 950 }) {
  const [v, setV] = useState(0);
  useEffect(() => {
    const s = performance.now();
    const run = (now) => {
      const p = Math.min((now - s) / duration, 1);
      setV(Math.round((1 - Math.pow(1 - p, 3)) * to));
      if (p < 1) requestAnimationFrame(run);
    };
    requestAnimationFrame(run);
  }, [to, duration]);
  return <>{v}</>;
}

function Section({ title, children, delay = 0 }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay, duration: 0.4 }}
      className="bg-panel border border-border rounded-xl p-5 space-y-3 shadow-card"
    >
      <p className="text-xs font-bold text-dim uppercase tracking-widest">{title}</p>
      {children}
    </motion.div>
  );
}

export default function DiagnosisReport({ result, onReset }) {
  const { prediction, confidence, probabilities } = result;
  const info     = INFO[prediction] || INFO.notumor;
  const pct      = Math.round(confidence * 100);
  const [expanded,   setExpanded]   = useState(false);
  const topRef   = useRef();

  useEffect(() => {
    setTimeout(() => topRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 80);
  }, []);

  const riskBarColor = { high: 'bg-risk-high', medium: 'bg-risk-medium', low: 'bg-risk-low' }[info.risk];

  return (
    <motion.div
      ref={topRef}
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45 }}
      className="space-y-3"
    >
      {/* ── Report header ── */}
      <div className="bg-panel border border-border rounded-xl px-5 py-3.5 flex items-center justify-between shadow-card">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-card border border-border flex items-center justify-center">
            <svg className="w-4 h-4 text-muted" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 00-3.375-3.375h-1.5A1.125 1.125 0 0113.5 7.125v-1.5a3.375 3.375 0 00-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 00-9-9z" />
            </svg>
          </div>
          <div>
            <p className="text-xs font-bold text-text tracking-wide">AI DIAGNOSIS REPORT</p>
            <p className="text-xs text-dim">{new Date().toLocaleString('en-US', { dateStyle: 'medium', timeStyle: 'short' })}</p>
          </div>
        </div>
        <button
          onClick={onReset}
          className="text-xs text-brand hover:text-blue-300 font-semibold transition-colors"
        >
          ← New Scan
        </button>
      </div>

      {/* ── Primary diagnosis ── */}
      <motion.div
        initial={{ opacity: 0, scale: 0.99 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ delay: 0.08 }}
        className={`bg-panel border border-border rounded-xl p-5 border-l-4 ${info.accentBorder} shadow-card`}
      >
        <div className="flex items-start justify-between gap-4 flex-wrap mb-3">
          <div>
            <p className="text-xs font-bold text-dim uppercase tracking-widest mb-1.5">Primary Diagnosis</p>
            <h2 className="text-2xl font-extrabold text-text tracking-tight">{info.headline}</h2>
          </div>
          <RiskBadge level={info.risk} />
        </div>
        <p className="text-sm text-muted leading-relaxed">{info.description}</p>
      </motion.div>

      {/* ── Confidence score ── */}
      <Section title="Model Confidence" delay={0.12}>
        <div className="flex items-end justify-between mb-3">
          <p className="text-xs text-muted">Prediction certainty</p>
          <span className="text-3xl font-black text-text font-mono leading-none">
            <CountUp to={pct} /><span className="text-xl text-muted">%</span>
          </span>
        </div>
        <div className="h-2.5 bg-border rounded-full overflow-hidden">
          <motion.div
            className={`h-full rounded-full ${riskBarColor}`}
            initial={{ width: 0 }}
            animate={{ width: `${pct}%` }}
            transition={{ duration: 1.1, ease: [0.4, 0, 0.2, 1], delay: 0.15 }}
          />
        </div>
        <div className="flex justify-between text-xs text-dim mt-1.5">
          <span>0%</span>
          <span className={pct >= 80 ? 'text-risk-low' : pct >= 50 ? 'text-risk-medium' : 'text-risk-high'}>
            {pct >= 80 ? 'High confidence' : pct >= 50 ? 'Moderate confidence' : 'Low confidence'}
          </span>
          <span>100%</span>
        </div>
      </Section>

      {/* ── Probability breakdown ── */}
      <Section title="Class Probability Breakdown" delay={0.17}>
        <ConfidenceBars probabilities={probabilities} prediction={prediction} />
      </Section>

      {/* ── AI Explanation ── */}
      <Section title="AI Explanation" delay={0.21}>
        <p className="text-sm text-muted leading-relaxed">{info.explanation}</p>
      </Section>

      {/* ── Clinical recommendation ── */}
      <Section title="Clinical Recommendation" delay={0.25}>
        <p className="text-sm text-muted leading-relaxed">{info.recommendation}</p>
      </Section>

      {/* ── Expandable detailed analysis ── */}
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.29 }}
        className="bg-panel border border-border rounded-xl overflow-hidden shadow-card"
      >
        <button
          onClick={() => setExpanded(v => !v)}
          className="w-full px-5 py-4 flex items-center justify-between hover:bg-card/50 transition-colors"
        >
          <p className="text-xs font-bold text-dim uppercase tracking-widest">Detailed Analysis</p>
          <motion.svg
            animate={{ rotate: expanded ? 180 : 0 }} transition={{ duration: 0.2 }}
            className="w-4 h-4 text-muted" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}
          >
            <path strokeLinecap="round" strokeLinejoin="round" d="M19 9l-7 7-7-7" />
          </motion.svg>
        </button>

        <AnimatePresence>
          {expanded && (
            <motion.div
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: 'auto', opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={{ duration: 0.28 }}
              className="overflow-hidden"
            >
              <div className="px-5 pb-5 border-t border-border space-y-4 pt-4">
                {/* Imaging features */}
                <div>
                  <p className="text-xs font-bold text-dim uppercase tracking-widest mb-3">Characteristic Imaging Features</p>
                  <ul className="space-y-2">
                    {info.features.map((f, i) => (
                      <motion.li
                        key={i}
                        initial={{ opacity: 0, x: -6 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ delay: i * 0.05 }}
                        className="flex items-start gap-2.5 text-sm text-muted"
                      >
                        <span className="w-1.5 h-1.5 rounded-full bg-border-light mt-1.5 flex-shrink-0" />
                        {f}
                      </motion.li>
                    ))}
                  </ul>
                </div>

                {/* Model info */}
                <div className="bg-card border border-border rounded-lg p-4">
                  <p className="text-xs font-bold text-dim uppercase tracking-widest mb-3">Model Information</p>
                  <div className="grid grid-cols-2 gap-x-6 gap-y-1.5 text-xs font-mono">
                    {[
                      ['Architecture', 'EfficientNetB0'],
                      ['Pretrained on', 'ImageNet'],
                      ['Training samples', '5,712 MRI scans'],
                      ['Test accuracy', '92.94%'],
                      ['Strategy', 'Two-phase fine-tuning'],
                      ['Input size', '224 × 224 px'],
                    ].map(([k, v]) => (
                      <><span className="text-dim">{k}</span><span className="text-text-soft">{v}</span></>
                    ))}
                  </div>
                </div>

                {/* Grad-CAM heatmap */}
                <GradCAMPanel file={result._file} />
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </motion.div>

      {/* ── Disclaimer ── */}
      <motion.div
        initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.33 }}
        className="flex items-start gap-3 bg-amber-950/20 border border-amber-900/30 rounded-xl p-4"
      >
        <svg className="w-4 h-4 text-risk-medium flex-shrink-0 mt-0.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126z" />
        </svg>
        <p className="text-xs text-amber-300/70 leading-relaxed">
          <span className="font-semibold text-amber-300/90">Medical Disclaimer: </span>
          This AI analysis is for research and educational purposes only. It is not a certified medical device and must not replace professional clinical diagnosis. Always consult a licensed physician or radiologist for medical decisions.
        </p>
      </motion.div>
    </motion.div>
  );
}
