import React from 'react';
import { Activity, Compass, Database, BarChart2, Settings } from 'lucide-react';

interface SidebarProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
}

export const Sidebar: React.FC<SidebarProps> = ({ activeTab, setActiveTab }) => {
  const navItems = [
    { id: 'ask', label: 'Ask', icon: Activity },
    { id: 'explore', label: 'Explore', icon: Compass },
    { id: 'sources', label: 'Sources', icon: Database },
    { id: 'analytics', label: 'Analytics', icon: BarChart2 },
    { id: 'settings', label: 'Settings', icon: Settings },
  ];

  return (
    <aside className="w-56 h-full flex flex-col justify-between py-8 px-6 bg-transparent z-20 shrink-0 select-none relative">
      <div className="space-y-8">
        {/* Brand Title */}
        <div className="px-1 pt-1">
          <div className="flex flex-col">
            <span className="font-serif tracking-[0.22em] text-lg font-bold bg-gradient-to-r from-[#fae9a8] via-[#d4af37] to-[#b8860b] bg-clip-text text-transparent uppercase drop-shadow-[0_2px_10px_rgba(212,175,55,0.3)]">
              HACKER HOUSE
            </span>
            <span className="font-serif tracking-[0.45em] text-[11px] font-semibold text-gold-400/90 uppercase ml-0.5">
              GOA
            </span>
          </div>
        </div>

        {/* Navigation Items */}
        <nav className="space-y-2 pt-2">
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-3.5 px-3 py-2.5 rounded-lg text-sm font-medium transition-all duration-300 relative group cursor-pointer ${
                  isActive
                    ? 'text-gold-300 bg-gradient-to-r from-gold-500/15 via-gold-500/5 to-transparent border-l-2 border-gold-400 font-semibold'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.03]'
                }`}
              >
                <Icon
                  size={17}
                  className={`transition-colors duration-300 ${
                    isActive
                      ? 'text-gold-400 drop-shadow-[0_0_8px_rgba(229,193,88,0.6)]'
                      : 'text-slate-500 group-hover:text-slate-300'
                  }`}
                />
                <span className="tracking-wide text-xs">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Decorative vertical glowing ribbon/wave on the right edge */}
      <svg
        className="absolute right-0 top-0 bottom-0 h-full w-8 pointer-events-none text-gold-500/20"
        viewBox="0 0 32 800"
        fill="none"
        preserveAspectRatio="none"
      >
        <path
          d="M 16 0 C 30 200, 2 400, 20 600 C 28 700, 10 800, 16 800"
          stroke="url(#goldRibbon)"
          strokeWidth="1.2"
        />
        <defs>
          <linearGradient id="goldRibbon" x1="0" y1="0" x2="0" y2="800" gradientUnits="userSpaceOnUse">
            <stop stopColor="#d4af37" stopOpacity="0" />
            <stop offset="0.2" stopColor="#d4af37" stopOpacity="0.4" />
            <stop offset="0.5" stopColor="#fae9a8" stopOpacity="0.7" />
            <stop offset="0.8" stopColor="#b8860b" stopOpacity="0.3" />
            <stop offset="1" stopColor="#d4af37" stopOpacity="0" />
          </linearGradient>
        </defs>
      </svg>
    </aside>
  );
};
