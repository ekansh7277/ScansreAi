/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        bg:       '#0a0d14',
        panel:    '#0f1420',
        card:     '#141926',
        border:   '#1e2535',
        'border-light': '#2a3347',
        muted:    '#7a8ba8',
        dim:      '#3d4f6e',
        text:     '#dde4f0',
        'text-soft': '#a8b8d0',
        brand:    '#4f7ef8',
        'brand-hover': '#3d6de8',
        cls: {
          glioma:     '#f87171',
          meningioma: '#fb923c',
          notumor:    '#4ade80',
          pituitary:  '#c084fc',
        },
        risk: {
          high:   '#ef4444',
          medium: '#f59e0b',
          low:    '#22c55e',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      boxShadow: {
        card:  '0 1px 3px rgba(0,0,0,0.5), 0 1px 2px rgba(0,0,0,0.4)',
        panel: '0 4px 24px rgba(0,0,0,0.6)',
        'inner-top': 'inset 0 1px 0 rgba(255,255,255,0.04)',
      },
      keyframes: {
        'fade-up':  { from: { opacity: 0, transform: 'translateY(14px)' }, to: { opacity: 1, transform: 'translateY(0)' } },
        'fade-in':  { from: { opacity: 0 }, to: { opacity: 1 } },
        'slide-r':  { from: { opacity: 0, transform: 'translateX(-10px)' }, to: { opacity: 1, transform: 'translateX(0)' } },
        'pulse-s':  { '0%,100%': { opacity: 1 }, '50%': { opacity: 0.25 } },
        'scan':     { '0%': { top: '8%' }, '100%': { top: '92%' } },
      },
      animation: {
        'fade-up':  'fade-up 0.45s ease forwards',
        'fade-in':  'fade-in 0.35s ease forwards',
        'slide-r':  'slide-r 0.3s ease forwards',
        'pulse-s':  'pulse-s 1.6s ease-in-out infinite',
        'scan':     'scan 2.2s linear infinite',
      },
    },
  },
  plugins: [],
}
