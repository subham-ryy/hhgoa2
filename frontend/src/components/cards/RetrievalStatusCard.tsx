import React from 'react';
import { Sparkles, Check, Loader2 } from 'lucide-react';
import { PipelineStatus } from '../../types/api';

interface RetrievalStatusCardProps {
  status: PipelineStatus;
  latencyMs: number;
  totalLatencyMs?: number;
  sttLatencyMs?: number;
}

export const RetrievalStatusCard: React.FC<RetrievalStatusCardProps> = ({
  status,
  latencyMs,
  totalLatencyMs,
  sttLatencyMs,
}) => {
  // Stepper state determination
  const isSearchDone = status === 'ranking' || status === 'answering' || status === 'ready';
  const isSearchActive = status === 'retrieval' || status === 'stt_streaming';
  const isRankDone = status === 'answering' || status === 'ready';
  const isRankActive = status === 'ranking';
  const isAnswerDone = status === 'ready';
  const isAnswerActive = status === 'answering';

  return (
    <div className="glass-panel rounded-2xl p-6 relative overflow-hidden transition-all duration-300 hover:border-white/[0.12] flex items-center justify-between min-h-[220px] w-full">
      {/* Left Stepper */}
      <div className="space-y-3.5 flex-1 max-w-[200px] z-10">
        {/* Header */}
        <div className="flex items-center gap-2">
          <Sparkles size={13} className="text-gold-400" />
          <span className="text-[10px] uppercase font-mono tracking-[0.2em] font-semibold text-gold-400/90">
            Retrieval Status
          </span>
        </div>

        {/* 4 Steps */}
        <div className="space-y-3 pt-1">
          {/* 1. Understanding query */}
          <div className="flex items-center gap-2.5 text-xs">
            <div className="w-4 h-4 rounded-full bg-emerald-500/20 border border-emerald-500/40 flex items-center justify-center shrink-0">
              <Check size={10} className="text-emerald-400" />
            </div>
            <span className="text-slate-200 font-medium tracking-tight">Understanding query</span>
          </div>

          {/* 2. Searching knowledge */}
          <div className="flex items-center gap-2.5 text-xs">
            <div
              className={`w-4 h-4 rounded-full flex items-center justify-center shrink-0 ${
                isSearchDone
                  ? 'bg-emerald-500/20 border border-emerald-500/40'
                  : isSearchActive
                  ? 'bg-amber-500/20 border border-amber-400 shadow-[0_0_8px_#f59e0b]'
                  : 'border border-slate-600 bg-white/[0.02]'
              }`}
            >
              {isSearchDone ? (
                <Check size={10} className="text-emerald-400" />
              ) : isSearchActive ? (
                <Loader2 size={10} className="text-amber-400 animate-spin" />
              ) : (
                <div className="w-1.5 h-1.5 rounded-full bg-slate-600" />
              )}
            </div>
            <span
              className={
                isSearchActive
                  ? 'text-amber-300 font-medium'
                  : isSearchDone
                  ? 'text-slate-200 font-medium'
                  : 'text-slate-500'
              }
            >
              Searching knowledge
            </span>
          </div>

          {/* 3. Ranking results */}
          <div className="flex items-center gap-2.5 text-xs">
            <div
              className={`w-4 h-4 rounded-full flex items-center justify-center shrink-0 ${
                isRankDone
                  ? 'bg-emerald-500/20 border border-emerald-500/40'
                  : isRankActive
                  ? 'bg-amber-500/20 border border-amber-400'
                  : 'border border-slate-700 bg-white/[0.02]'
              }`}
            >
              {isRankDone ? (
                <Check size={10} className="text-emerald-400" />
              ) : isRankActive ? (
                <Loader2 size={10} className="text-amber-400 animate-spin" />
              ) : (
                <div className="w-1.5 h-1.5 rounded-full bg-slate-700" />
              )}
            </div>
            <span
              className={
                isRankActive
                  ? 'text-amber-300 font-medium'
                  : isRankDone
                  ? 'text-slate-200 font-medium'
                  : 'text-slate-500'
              }
            >
              Ranking results
            </span>
          </div>

          {/* 4. Preparing answer */}
          <div className="flex items-center gap-2.5 text-xs">
            <div
              className={`w-4 h-4 rounded-full flex items-center justify-center shrink-0 ${
                isAnswerDone
                  ? 'bg-emerald-500/20 border border-emerald-500/40'
                  : isAnswerActive
                  ? 'bg-amber-500/20 border border-amber-400'
                  : 'border border-slate-700 bg-white/[0.02]'
              }`}
            >
              {isAnswerDone ? (
                <Check size={10} className="text-emerald-400" />
              ) : isAnswerActive ? (
                <Loader2 size={10} className="text-amber-400 animate-spin" />
              ) : (
                <div className="w-1.5 h-1.5 rounded-full bg-slate-700" />
              )}
            </div>
            <span
              className={
                isAnswerActive
                  ? 'text-amber-300 font-medium'
                  : isAnswerDone
                  ? 'text-slate-200 font-medium'
                  : 'text-slate-500'
              }
            >
              Preparing answer
            </span>
          </div>
        </div>
      </div>

      {/* Right Latency Badge with Bigger, Wider Luminous Constellation Sphere */}
      <div className="relative w-[300px] h-[210px] flex items-center justify-center shrink-0 -mr-6 pointer-events-none">
        {/* Subtle Ambient Radial Center Glow */}
        <div className="absolute w-36 h-36 rounded-full bg-gold-500/12 blur-3xl pointer-events-none" />

        {/* Enlarged & Wider Neural Constellation Sphere Graphic */}
        <img
          src="/rings_clean.png"
          alt="Neural Constellation Sphere"
          className="absolute inset-0 w-full h-full object-contain filter contrast-125 brightness-110 pointer-events-none transform scale-125"
        />

        {/* Big Bold Latency Metric Centered in Rings */}
        <div className="relative z-10 flex flex-col items-center justify-center pointer-events-none mt-1">
          <div className="flex items-baseline gap-0.5">
            <span className="text-5xl font-extrabold text-white font-sans tracking-tight drop-shadow-[0_2px_14px_rgba(0,0,0,0.95)]">
              {latencyMs}
            </span>
            <span className="text-sm font-mono font-semibold text-gold-400">
              ms
            </span>
          </div>
          <span className="text-[10px] uppercase font-mono tracking-[0.24em] text-gold-400/90 font-semibold -mt-0.5">
            RAG TIME
          </span>

          {/* Full Pipeline / E2E Latency in Crisp Small Letters */}
          {totalLatencyMs && totalLatencyMs > latencyMs ? (
            <div className="mt-1.5 flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-black/50 border border-white/[0.08] text-[9px] font-mono text-slate-400 tracking-wide backdrop-blur-md shadow-sm">
              <span>Full E2E: <strong className="text-slate-200">{totalLatencyMs}ms</strong></span>
              {sttLatencyMs && sttLatencyMs > 0 ? (
                <span className="text-slate-500">(STT: {sttLatencyMs}ms)</span>
              ) : null}
            </div>
          ) : (
            <div className="mt-1 text-[9px] font-mono text-slate-400 tracking-wide">
              Full E2E: {latencyMs}ms
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
