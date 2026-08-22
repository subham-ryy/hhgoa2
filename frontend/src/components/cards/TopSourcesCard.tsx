import React from 'react';
import { ListFilter, ChevronRight, ExternalLink } from 'lucide-react';
import { Passage } from '../../types/api';

interface TopSourcesCardProps {
  passages?: Passage[];
  onViewAll?: () => void;
}

export const TopSourcesCard: React.FC<TopSourcesCardProps> = ({
  passages,
  onViewAll,
}) => {
  const defaultSources: Passage[] = [
    {
      id: '01',
      title: 'भारत के राज्य और राजधानी',
      source: 'hi.wikipedia.org',
      score: 0.93,
      url: 'https://hi.wikipedia.org',
    },
    {
      id: '02',
      title: 'Maharashtra: An Overview',
      source: 'india.gov.in',
      score: 0.89,
      url: 'https://india.gov.in',
    },
    {
      id: '03',
      title: 'महाराष्ट्र का इतिहास और भूगोल',
      source: 'bharatstudies.in',
      score: 0.86,
      url: 'https://bharatstudies.in',
    },
  ];

  const sourceList = passages && passages.length > 0 ? passages.slice(0, 3) : defaultSources;

  return (
    <div className="glass-panel rounded-2xl p-5 relative overflow-hidden transition-all duration-300 hover:border-white/[0.12] flex flex-col justify-between min-h-[195px]">
      {/* Header */}
      <div className="flex items-center justify-between pb-1">
        <div className="flex items-center gap-2">
          <ListFilter size={14} className="text-gold-400" />
          <span className="text-[10px] uppercase font-mono tracking-[0.2em] font-semibold text-gold-400/90">
            Top Sources
          </span>
        </div>
      </div>

      {/* Sources List */}
      <div className="space-y-2.5 my-1 divide-y divide-white/[0.04]">
        {sourceList.map((item, idx) => {
          const indexNum = item.id ? String(item.id).padStart(2, '0') : String(idx + 1).padStart(2, '0');
          const score = item.score ? item.score.toFixed(2) : '0.90';

          return (
            <div
              key={idx}
              className="pt-2 first:pt-0 flex items-center justify-between group cursor-pointer"
              onClick={onViewAll}
            >
              <div className="flex items-start gap-3">
                {/* Index Num */}
                <span className="font-mono text-xs font-semibold text-slate-500 group-hover:text-gold-400 transition-colors pt-0.5">
                  {indexNum}
                </span>

                {/* Title & Domain */}
                <div className="space-y-0.5">
                  <h4 className="text-xs font-medium text-slate-200 group-hover:text-gold-300 transition-colors line-clamp-1">
                    {item.title || 'Knowledge Base Passage'}
                  </h4>
                  <p className="text-[10px] font-mono text-slate-500 flex items-center gap-1">
                    <span>{item.source || 'qdrant://hi_passages'}</span>
                    <ExternalLink size={9} className="opacity-0 group-hover:opacity-100 transition-opacity" />
                  </p>
                </div>
              </div>

              {/* Similarity Score Pill */}
              <div className="flex items-center gap-2 shrink-0 pl-2">
                <span className="font-mono text-xs font-semibold text-slate-300">
                  {score}
                </span>
                <div className="w-10 h-1 rounded-full bg-white/[0.06] overflow-hidden hidden sm:block">
                  <div
                    className="h-full bg-gradient-to-r from-gold-600 to-amber-400 rounded-full"
                    style={{ width: `${parseFloat(score) * 100}%` }}
                  />
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Footer Link */}
      <div className="pt-2 border-t border-white/[0.04] flex justify-end">
        <button
          onClick={onViewAll}
          className="text-[11px] font-mono font-semibold text-slate-400 hover:text-gold-400 flex items-center gap-1 uppercase tracking-wider transition-colors cursor-pointer"
        >
          <span>View all sources</span>
          <ChevronRight size={13} className="text-gold-400" />
        </button>
      </div>
    </div>
  );
};
