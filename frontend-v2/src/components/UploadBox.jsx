import { useRef, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';

const ALLOWED = ['image/jpeg', 'image/png', 'image/bmp', 'image/tiff', 'image/webp'];

export default function UploadBox({ file, onFile, onClear, disabled }) {
  const [drag, setDrag]   = useState(false);
  const [err,  setErr]    = useState('');
  const ref               = useRef();

  function pick(f) {
    if (!f) return;
    if (!ALLOWED.includes(f.type) && !/\.(jpg|jpeg|png|bmp|tiff?|webp)$/i.test(f.name)) {
      setErr('Unsupported format. Use JPEG, PNG, BMP, TIFF, or WebP.'); return;
    }
    if (f.size > 20 * 1024 * 1024) { setErr('File too large. Max 20 MB.'); return; }
    setErr('');
    onFile(f);
  }

  return (
    <div className="space-y-3">
      <input ref={ref} type="file" accept="image/*" hidden onChange={e => pick(e.target.files[0])} />

      <AnimatePresence mode="wait">
        {!file ? (
          <motion.div
            key="drop"
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            onDragOver={e => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={e => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]); }}
            onClick={() => !disabled && ref.current.click()}
            className={`border-2 border-dashed rounded-xl h-48 flex flex-col items-center justify-center gap-3 cursor-pointer transition-all duration-200
              ${drag ? 'border-brand bg-brand/5' : 'border-border hover:border-border-light hover:bg-card/50'}
              ${disabled ? 'pointer-events-none opacity-40' : ''}`}
          >
            <div className="w-12 h-12 rounded-xl bg-card border border-border flex items-center justify-center">
              <svg className="w-6 h-6 text-muted" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
              </svg>
            </div>
            <div className="text-center">
              <p className="text-sm font-medium text-text">
                Drop scan here or <span className="text-brand">browse</span>
              </p>
              <p className="text-xs text-dim mt-1">JPEG · PNG · BMP · TIFF · WebP · max 20 MB</p>
            </div>
          </motion.div>
        ) : (
          <motion.div
            key="preview"
            initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
            className="rounded-xl overflow-hidden border border-border bg-black"
          >
            <div className="relative">
              <img src={URL.createObjectURL(file)} alt="MRI preview" className="w-full max-h-56 object-contain" />
              <button
                onClick={onClear}
                className="absolute top-2 right-2 w-7 h-7 rounded-full bg-panel/90 border border-border flex items-center justify-center text-muted hover:text-text transition-colors"
              >
                <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
                </svg>
              </button>
            </div>
            <div className="px-4 py-2.5 flex items-center justify-between border-t border-border">
              <div className="min-w-0">
                <p className="text-xs font-medium text-text truncate">{file.name}</p>
                <p className="text-xs text-dim">{(file.size / 1024).toFixed(1)} KB</p>
              </div>
              <span className="flex items-center gap-1.5 text-xs text-risk-low font-semibold flex-shrink-0">
                <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M4.5 12.75l6 6 9-13.5" />
                </svg>
                Ready
              </span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {err && (
          <motion.p
            initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }} exit={{ opacity: 0, height: 0 }}
            className="text-xs text-risk-high bg-red-950/30 border border-red-900/40 rounded-lg px-3 py-2"
          >
            {err}
          </motion.p>
        )}
      </AnimatePresence>
    </div>
  );
}
