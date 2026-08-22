import React, { useState } from 'react';
import { Sparkles, Play, Square, Copy, Check, ExternalLink } from 'lucide-react';
import { useTTS } from '../../hooks/useTTS';

interface AnswerCardProps {
  answerText?: string;
  onOpenSources?: () => void;
}

export const AnswerCard: React.FC<AnswerCardProps> = ({
  answerText,
  onOpenSources,
}) => {
  const { speak, stop, isPlaying } = useTTS();
  const [copied, setCopied] = useState(false);

  // Dynamic answer text from Voice RAG pipeline
  const currentAnswer = answerText || 'उत्तर यहाँ प्रदर्शित होगा... (Ask a question to see the answer)';
  const isPlaceholder = !answerText;

  const handleCopy = () => {
    if (!answerText) return;
    navigator.clipboard.writeText(answerText);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handlePlay = () => {
    if (!answerText) return;
    if (isPlaying) {
      stop();
    } else {
      speak(answerText, 'hi-IN');
    }
  };

  return (
    <div
      className="relative rounded-2xl p-6 overflow-hidden transition-all duration-300 hover:border-white/[0.15] flex items-center justify-between min-h-[220px] w-full"
      style={{
        background: 'linear-gradient(135deg, rgba(23, 29, 38, 1) 0%, rgba(9, 11, 15, 0.98) 100%)',
        backdropFilter: 'blur(24px)',
        WebkitBackdropFilter: 'blur(24px)',
        border: '1px solid rgba(255, 255, 255, 0.09)',
        boxShadow: '0 18px 45px -10px rgba(0, 0, 0, 0.85), inset 0 1px 0 0 rgba(255, 255, 255, 0.06)',
      }}
    >
      {/* Left Column: Answer Text & Actions */}
      <div className="relative z-20 flex-1 max-w-[340px] space-y-4 flex flex-col justify-between h-full">
        {/* Header */}
        <div className="flex items-center gap-2">
          <Sparkles size={13} className="text-gold-400" />
          <span className="text-[10px] uppercase font-mono tracking-[0.2em] font-semibold text-gold-400/90">
            Answer
          </span>
        </div>

        {/* Dynamic Answer Heading & Text */}
        <div className="space-y-2">
          <h2
            className={`font-indic leading-snug drop-shadow-[0_2px_8px_rgba(0,0,0,0.8)] line-clamp-4 ${
              isPlaceholder
                ? 'text-base font-normal text-slate-500 italic'
                : 'text-lg sm:text-xl font-bold text-white'
            }`}
          >
            {currentAnswer}
          </h2>
        </div>

        {/* Action Buttons */}
        <div className="flex items-center gap-3 pt-1">
          {/* PLAY button (Gold Active Accent) */}
          <button
            onClick={handlePlay}
            disabled={!answerText}
            className={`flex items-center gap-1.5 px-4 py-1.5 rounded-full text-xs font-semibold uppercase tracking-wider transition-all duration-300 ${
              !answerText
                ? 'opacity-40 cursor-not-allowed bg-white/[0.03] text-slate-500 border border-white/[0.05]'
                : isPlaying
                ? 'bg-amber-500/30 text-amber-300 border border-amber-400 shadow-[0_0_12px_rgba(245,158,11,0.4)] animate-pulse cursor-pointer'
                : 'bg-gold-500/15 hover:bg-gold-500/25 text-gold-300 border border-gold-500/40 hover:border-gold-400/70 shadow-[0_0_10px_rgba(212,175,55,0.15)] cursor-pointer'
            }`}
          >
            {isPlaying ? <Square size={11} className="fill-amber-300" /> : <Play size={11} className="fill-gold-300" />}
            <span>{isPlaying ? 'STOP' : 'PLAY'}</span>
          </button>

          {/* COPY button */}
          <button
            onClick={handleCopy}
            disabled={!answerText}
            className={`flex items-center gap-1.5 px-4 py-1.5 rounded-full text-xs font-semibold uppercase tracking-wider transition-colors ${
              !answerText
                ? 'opacity-40 cursor-not-allowed bg-white/[0.03] text-slate-500 border border-white/[0.05]'
                : 'bg-white/[0.05] hover:bg-white/[0.09] text-slate-300 border border-white/[0.08] hover:border-white/[0.2] cursor-pointer'
            }`}
          >
            {copied ? <Check size={11} className="text-emerald-400" /> : <Copy size={11} />}
            <span>{copied ? 'COPIED' : 'COPY'}</span>
          </button>

          {/* SOURCE button */}
          <button
            onClick={onOpenSources}
            className="flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-white/[0.05] hover:bg-white/[0.09] text-slate-300 border border-white/[0.08] hover:border-white/[0.2] text-xs font-semibold uppercase tracking-wider transition-colors cursor-pointer"
          >
            <ExternalLink size={11} />
            <span>SOURCE</span>
          </button>
        </div>
      </div>

      {/* Right Column: 3D Topographic Relief Map with Pin & Mumbai Title */}
      <div className="relative w-[340px] h-[200px] flex items-center justify-end overflow-hidden -mr-4 select-none pointer-events-none">
        {/* Soft Left Fade Gradient */}
        <div className="absolute inset-y-0 left-0 w-24 bg-gradient-to-r from-[#171d26] via-[#171d26]/40 to-transparent z-10" />

        {/* 3D Map Image Cropped on Coast, Pin & Mumbai */}
        <img
          src="/map.png"
          alt="Maharashtra 3D Relief Map"
          className="w-full h-full object-cover filter contrast-110 brightness-105"
          style={{
            objectPosition: '20% 25%',
            transform: 'scale(1.25)',
          }}
        />
      </div>
    </div>
  );
};
