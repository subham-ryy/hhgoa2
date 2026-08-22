import React, { useState, useRef, useEffect } from 'react';
import { Globe, Mic, Cpu, ChevronDown, Check, MicOff } from 'lucide-react';
import { SUPPORTED_LANGUAGES, PipelineStatus } from '../../types/api';

interface BottomDockProps {
  status: PipelineStatus;
  selectedLanguage: string;
  setSelectedLanguage: (lang: string) => void;
  inputMode: 'voice' | 'text';
  setInputMode: (mode: 'voice' | 'text') => void;
  engine: string;
  setEngine: (engine: string) => void;
  onToggleSession: () => void;
}

export const BottomDock: React.FC<BottomDockProps> = ({
  status,
  selectedLanguage,
  setSelectedLanguage,
  inputMode,
  setInputMode,
  engine,
  setEngine,
  onToggleSession,
}) => {
  const [isLangOpen, setIsLangOpen] = useState(false);
  const [isModeOpen, setIsModeOpen] = useState(false);
  const [isEngineOpen, setIsEngineOpen] = useState(false);

  const langRef = useRef<HTMLDivElement>(null);
  const modeRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<HTMLDivElement>(null);

  const isListening = status === 'listening' || status === 'stt_streaming';

  // Close popovers on click outside
  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (langRef.current && !langRef.current.contains(e.target as Node)) {
        setIsLangOpen(false);
      }
      if (modeRef.current && !modeRef.current.contains(e.target as Node)) {
        setIsModeOpen(false);
      }
      if (engineRef.current && !engineRef.current.contains(e.target as Node)) {
        setIsEngineOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const currentLang = SUPPORTED_LANGUAGES.find((l) => l.code === selectedLanguage) || SUPPORTED_LANGUAGES[0];

  return (
    <footer className="h-16 px-8 border-t border-white/[0.06] bg-obsidian-950/85 backdrop-blur-2xl flex items-center justify-between z-20 shrink-0 select-none">
      {/* Left Config Pills */}
      <div className="flex items-center gap-6">
        {/* 1. Language Dropdown */}
        <div className="relative" ref={langRef}>
          <button
            onClick={() => setIsLangOpen(!isLangOpen)}
            className="flex items-center gap-2.5 px-3 py-1.5 rounded-lg hover:bg-white/[0.04] transition-colors text-xs font-medium text-slate-300 group cursor-pointer"
          >
            <Globe size={15} className="text-gold-400/80 group-hover:text-gold-400" />
            <div className="flex flex-col text-left">
              <span className="text-[10px] text-slate-500 font-mono tracking-wider uppercase">Language</span>
              <span className="font-semibold text-slate-200 flex items-center gap-1">
                {currentLang.nativeLabel} ({currentLang.label})
                <ChevronDown size={13} className="text-slate-500" />
              </span>
            </div>
          </button>

          {isLangOpen && (
            <div className="absolute bottom-full mb-2 left-0 w-64 max-h-80 overflow-y-auto bg-obsidian-900/95 backdrop-blur-2xl border border-white/[0.08] rounded-xl shadow-2xl p-1.5 z-50 divide-y divide-white/[0.04]">
              <div className="px-3 py-1.5 text-[10px] uppercase font-mono tracking-wider text-gold-400/70 font-semibold">
                Available Languages
              </div>
              <div className="py-1">
                {SUPPORTED_LANGUAGES.map((lang) => (
                  <button
                    key={lang.code}
                    disabled={!lang.enabled}
                    onClick={() => {
                      if (lang.enabled) {
                        setSelectedLanguage(lang.code);
                        setIsLangOpen(false);
                      }
                    }}
                    className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-xs transition-colors ${
                      lang.code === selectedLanguage
                        ? 'bg-gold-500/20 text-gold-300 font-semibold'
                        : lang.enabled
                        ? 'text-slate-200 hover:bg-white/[0.05] cursor-pointer'
                        : 'text-slate-600 cursor-not-allowed opacity-50'
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span className="font-medium">{lang.nativeLabel}</span>
                      <span className="text-[11px] text-slate-500">({lang.label})</span>
                    </div>
                    {lang.code === selectedLanguage ? (
                      <Check size={14} className="text-gold-400" />
                    ) : !lang.enabled ? (
                      <span className="text-[9px] px-1.5 py-0.5 rounded bg-white/[0.04] text-slate-500 font-mono">
                        Coming Soon
                      </span>
                    ) : null}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="h-6 w-[1px] bg-white/[0.08]" />

        {/* 2. Mode Dropdown */}
        <div className="relative" ref={modeRef}>
          <button
            onClick={() => setIsModeOpen(!isModeOpen)}
            className="flex items-center gap-2.5 px-3 py-1.5 rounded-lg hover:bg-white/[0.04] transition-colors text-xs font-medium text-slate-300 group cursor-pointer"
          >
            <Mic size={15} className="text-gold-400/80 group-hover:text-gold-400" />
            <div className="flex flex-col text-left">
              <span className="text-[10px] text-slate-500 font-mono tracking-wider uppercase">Mode</span>
              <span className="font-semibold text-slate-200 flex items-center gap-1 capitalize">
                {inputMode}
                <ChevronDown size={13} className="text-slate-500" />
              </span>
            </div>
          </button>

          {isModeOpen && (
            <div className="absolute bottom-full mb-2 left-0 w-44 bg-obsidian-900/95 backdrop-blur-2xl border border-white/[0.08] rounded-xl shadow-2xl p-1.5 z-50">
              <button
                onClick={() => {
                  setInputMode('voice');
                  setIsModeOpen(false);
                }}
                className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-xs cursor-pointer ${
                  inputMode === 'voice'
                    ? 'bg-gold-500/20 text-gold-300 font-semibold'
                    : 'text-slate-200 hover:bg-white/[0.05]'
                }`}
              >
                <span>Voice (Microphone)</span>
                {inputMode === 'voice' && <Check size={14} className="text-gold-400" />}
              </button>
              <button
                onClick={() => {
                  setInputMode('text');
                  setIsModeOpen(false);
                }}
                className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-xs cursor-pointer ${
                  inputMode === 'text'
                    ? 'bg-gold-500/20 text-gold-300 font-semibold'
                    : 'text-slate-200 hover:bg-white/[0.05]'
                }`}
              >
                <span>Text Prompt</span>
                {inputMode === 'text' && <Check size={14} className="text-gold-400" />}
              </button>
            </div>
          )}
        </div>

        <div className="h-6 w-[1px] bg-white/[0.08]" />

        {/* 3. Engine Dropdown */}
        <div className="relative" ref={engineRef}>
          <button
            onClick={() => setIsEngineOpen(!isEngineOpen)}
            className="flex items-center gap-2.5 px-3 py-1.5 rounded-lg hover:bg-white/[0.04] transition-colors text-xs font-medium text-slate-300 group cursor-pointer"
          >
            <Cpu size={15} className="text-gold-400/80 group-hover:text-gold-400" />
            <div className="flex flex-col text-left">
              <span className="text-[10px] text-slate-500 font-mono tracking-wider uppercase">Engine</span>
              <span className="font-semibold text-slate-200 flex items-center gap-1">
                {engine}
                <ChevronDown size={13} className="text-slate-500" />
              </span>
            </div>
          </button>

          {isEngineOpen && (
            <div className="absolute bottom-full mb-2 left-0 w-52 bg-obsidian-900/95 backdrop-blur-2xl border border-white/[0.08] rounded-xl shadow-2xl p-1.5 z-50">
              {['Hybrid RAG', 'Fast QA Cache', 'Tier-2 Gemini'].map((eng) => (
                <button
                  key={eng}
                  onClick={() => {
                    setEngine(eng);
                    setIsEngineOpen(false);
                  }}
                  className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-xs cursor-pointer ${
                    engine === eng
                      ? 'bg-gold-500/20 text-gold-300 font-semibold'
                      : 'text-slate-200 hover:bg-white/[0.05]'
                  }`}
                >
                  <span>{eng}</span>
                  {engine === eng && <Check size={14} className="text-gold-400" />}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Right Primary Action CTA Button */}
      <div>
        <button
          onClick={onToggleSession}
          className={`flex items-center gap-2.5 px-6 py-2.5 rounded-xl text-xs font-semibold uppercase tracking-wider transition-all duration-300 cursor-pointer shadow-lg ${
            isListening
              ? 'bg-gradient-to-r from-red-600/90 to-amber-600/90 text-white shadow-red-500/20 animate-pulse border border-red-400/40'
              : 'bg-gradient-to-r from-gold-500/20 via-gold-500/30 to-gold-600/20 hover:from-gold-500/30 hover:to-gold-500/40 text-gold-200 border border-gold-400/30 hover:border-gold-400/60 shadow-[0_0_20px_rgba(212,175,55,0.15)] hover:shadow-[0_0_30px_rgba(212,175,55,0.3)]'
          }`}
        >
          {isListening ? (
            <>
              <MicOff size={16} className="text-white animate-bounce" />
              <span>END SESSION</span>
            </>
          ) : (
            <>
              <Mic size={16} className="text-gold-400" />
              <span>START TALKING</span>
            </>
          )}
        </button>
      </div>
    </footer>
  );
};
