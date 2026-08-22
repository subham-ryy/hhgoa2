/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        gold: {
          50: '#fffbf0',
          100: '#fef5d6',
          200: '#fde5a8',
          300: '#fad16f',
          400: '#e5c158',
          500: '#d4af37',
          600: '#b88b1f',
          700: '#946a16',
          800: '#7a5417',
          900: '#674418',
        },
        obsidian: {
          950: '#060709',
          900: '#0b0c10',
          850: '#101217',
          800: '#14161e',
          750: '#191c26',
          700: '#212533',
          600: '#2c3144',
          500: '#41475e',
        }
      },
      fontFamily: {
        serif: ['Cinzel', 'Playfair Display', 'Georgia', 'serif'],
        sans: ['Plus Jakarta Sans', 'Inter', 'sans-serif'],
        indic: ['Noto Sans Devanagari', 'sans-serif'],
      },
      boxShadow: {
        'gold-glow': '0 0 20px -2px rgba(212, 175, 55, 0.25)',
        'gold-glow-lg': '0 0 40px 0 rgba(212, 175, 55, 0.35)',
        'gold-inner': 'inset 0 0 15px rgba(212, 175, 55, 0.15)',
        'glass-card': '0 10px 40px -10px rgba(0, 0, 0, 0.7)',
      },
      backgroundImage: {
        'gold-gradient': 'linear-gradient(135deg, #f6d56d 0%, #d4af37 50%, #916b08 100%)',
        'glass-panel': 'linear-gradient(135deg, rgba(22, 25, 33, 0.78) 0%, rgba(13, 15, 20, 0.85) 100%)',
        'active-tab': 'linear-gradient(90deg, rgba(212, 175, 55, 0.14) 0%, rgba(212, 175, 55, 0.02) 100%)',
      }
    },
  },
  plugins: [],
}
