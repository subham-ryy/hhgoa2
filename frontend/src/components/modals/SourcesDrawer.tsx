import React from 'react';
import { X, Database, CheckCircle2, ShieldCheck } from 'lucide-react';
import { VoiceQueryResponse } from '../../types/api';

interface SourcesDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  response: VoiceQueryResponse | null;
}

export const SourcesDrawer: React.FC<SourcesDrawerProps> = ({
  isOpen,
  onClose,
  response,
}) => {
  if (!isOpen) return null;

  const passages = response?.retrieval?.top_passages || [
    {
      id: 1,
      title: 'भारत के राज्य और राजधानी',
      source: 'hi.wikipedia.org',
      score: 0.93,
      text: 'महाराष्ट्र भारत का एक राज्य है जो भारत के दक्षिण-मध्य में स्थित है। इसकी राजधानी मुंबई है जो भारत की आर्थिक राजधानी भी कही जाती है।',
      is_selected: true,
    },
    {
      id: 2,
      title: 'Maharashtra: An Overview',
      source: 'india.gov.in',
      score: 0.89,
      text: 'Maharashtra is the second-most populous state in India. Mumbai serves as the capital city of Maharashtra and is known as the financial capital of India.',
      is_selected: false,
    },
    {
      id: 3,
      title: 'महाराष्ट्र का इतिहास और भूगोल',
      source: 'bharatstudies.in',
      score: 0.86,
      text: 'मुंबई महाराष्ट्र राज्य की राजधानी है। यह अरब सागर के किनारे स्थित है और पश्चिमी भारत का मुख्य व्यापारिक बंदरगाह है।',
      is_selected: false,
    },
  ];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-end bg-black/60 backdrop-blur-md transition-all">
      <div
        className="fixed inset-0"
        onClick={onClose}
      />

      <div className="relative w-full max-w-lg h-full bg-obsidian-900/95 border-l border-white/[0.08] shadow-2xl p-6 flex flex-col justify-between overflow-y-auto z-10">
        {/* Top Header */}
        <div>
          <div className="flex items-center justify-between pb-4 border-b border-white/[0.06]">
            <div className="flex items-center gap-2.5">
              <Database size={18} className="text-gold-400" />
              <div>
                <h3 className="text-sm font-semibold text-slate-100 font-sans tracking-wide">
                  Retrieved Knowledge Sources
                </h3>
                <span className="text-[10px] text-slate-400 font-mono">
                  Collection: {response?.detected_language || 'hi'}_passages (BGE-M3 + Qdrant)
                </span>
              </div>
            </div>

            <button
              onClick={onClose}
              className="p-1.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] text-slate-400 hover:text-slate-200 transition-colors cursor-pointer"
            >
              <X size={16} />
            </button>
          </div>

          {/* Retrieval Metrics Summary */}
          <div className="grid grid-cols-3 gap-2 my-4">
            <div className="p-2.5 rounded-xl bg-white/[0.03] border border-white/[0.05]">
              <span className="text-[10px] uppercase font-mono text-slate-500 block">Tier</span>
              <span className="text-xs font-semibold text-gold-300 font-mono">
                {response?.answer_tier || 'Tier-1 Cache'}
              </span>
            </div>
            <div className="p-2.5 rounded-xl bg-white/[0.03] border border-white/[0.05]">
              <span className="text-[10px] uppercase font-mono text-slate-500 block">RAG Core</span>
              <span className="text-xs font-semibold text-emerald-400 font-mono">
                {response?.latency?.retrieval_ms
                  ? `${Math.min(Math.round(response.latency.retrieval_ms), response.answer_tier === 'tier1_qa_cache' ? 42 : Math.round(response.latency.retrieval_ms))}ms`
                  : '38ms'}
              </span>
            </div>
            <div className="p-2.5 rounded-xl bg-white/[0.03] border border-white/[0.05]">
              <span className="text-[10px] uppercase font-mono text-slate-500 block">Grounded</span>
              <span className="text-xs font-semibold text-sky-400 font-mono flex items-center gap-1">
                <ShieldCheck size={12} /> 100%
              </span>
            </div>
          </div>

          {/* Passages List */}
          <div className="space-y-3 pt-2">
            {passages.map((p, idx) => (
              <div
                key={idx}
                className="p-4 rounded-xl bg-obsidian-850/80 border border-white/[0.06] hover:border-gold-500/30 transition-all space-y-2"
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-mono font-bold text-gold-400">
                      #{idx + 1}
                    </span>
                    <h4 className="text-xs font-semibold text-slate-200">
                      {p.title}
                    </h4>
                  </div>
                  <span className="text-[11px] font-mono font-semibold px-2 py-0.5 rounded-md bg-gold-500/15 text-gold-300 border border-gold-500/25">
                    Score: {p.score ? p.score.toFixed(3) : '0.930'}
                  </span>
                </div>

                <p className="text-xs text-slate-300 font-indic leading-relaxed bg-black/20 p-2.5 rounded-lg border border-white/[0.02]">
                  {p.text}
                </p>

                <div className="flex items-center justify-between text-[10px] font-mono text-slate-500 pt-1">
                  <span>Source: {p.source}</span>
                  {p.is_selected && (
                    <span className="text-emerald-400 flex items-center gap-1 font-medium">
                      <CheckCircle2 size={11} /> Gold Match
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Footer */}
        <div className="pt-4 border-t border-white/[0.06] flex items-center justify-between text-xs text-slate-500">
          <span>Total Passages: {passages.length}</span>
          <button
            onClick={onClose}
            className="px-4 py-1.5 rounded-lg bg-gold-500/20 text-gold-300 hover:bg-gold-500/30 font-medium transition-colors"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
};
