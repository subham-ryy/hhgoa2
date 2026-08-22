import React from 'react';
import { MapPin } from 'lucide-react';

interface MapContourProps {
  locationName?: string;
}

export const MapContour: React.FC<MapContourProps> = ({ locationName = 'Mumbai' }) => {
  return (
    <div className="absolute right-0 top-0 bottom-0 w-[240px] pointer-events-none select-none overflow-hidden rounded-r-2xl opacity-90">
      {/* Dark gradient fade from left */}
      <div className="absolute inset-0 bg-gradient-to-r from-obsidian-900/90 via-transparent to-transparent z-10" />

      {/* SVG Topographic Contour Lines */}
      <svg
        className="absolute inset-0 w-full h-full text-gold-500/20"
        viewBox="0 0 240 200"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
      >
        {/* Outermost contour */}
        <path
          d="M 60 20 C 100 40, 140 10, 180 50 C 220 90, 210 160, 170 180 C 130 200, 90 170, 70 130 C 50 90, 20 0, 60 20 Z"
          stroke="currentColor"
          strokeWidth="1"
          strokeDasharray="3 3"
          className="opacity-30"
        />
        {/* Middle contour */}
        <path
          d="M 80 45 C 110 60, 145 35, 175 70 C 205 105, 195 145, 160 160 C 125 175, 95 150, 85 115 C 75 80, 50 30, 80 45 Z"
          stroke="currentColor"
          strokeWidth="1"
          className="opacity-40"
        />
        {/* Inner contour */}
        <path
          d="M 100 70 C 125 80, 145 60, 165 85 C 185 110, 175 135, 150 145 C 125 155, 110 135, 105 105 C 100 75, 75 60, 100 70 Z"
          stroke="currentColor"
          strokeWidth="1.2"
          className="opacity-60"
        />
        {/* Core contour */}
        <path
          d="M 120 90 C 135 95, 145 85, 155 100 C 165 115, 155 125, 140 130 C 125 135, 115 120, 115 105 C 115 90, 105 85, 120 90 Z"
          stroke="currentColor"
          strokeWidth="1.5"
          className="opacity-80"
        />
      </svg>

      {/* Radar Pulse Ripples Centered at Pin */}
      <div className="absolute top-[85px] left-[135px] -translate-x-1/2 -translate-y-1/2 flex items-center justify-center pointer-events-none">
        <div className="absolute w-12 h-12 rounded-full border border-gold-400/40 animate-radar" style={{ animationDelay: '0s' }} />
        <div className="absolute w-20 h-20 rounded-full border border-gold-400/25 animate-radar" style={{ animationDelay: '0.8s' }} />
        <div className="absolute w-28 h-28 rounded-full border border-gold-400/15 animate-radar" style={{ animationDelay: '1.6s' }} />

        {/* Ambient point glow */}
        <div className="w-8 h-8 rounded-full bg-gold-400/25 blur-md" />
      </div>

      {/* 3D Location Marker Pin */}
      <div className="absolute top-[52px] left-[135px] -translate-x-1/2 flex flex-col items-center z-20">
        <div className="relative flex items-center justify-center">
          <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-gold-600 via-amber-400 to-yellow-200 shadow-[0_0_15px_rgba(212,175,55,0.8)] flex items-center justify-center p-1.5 animate-bounce" style={{ animationDuration: '2.5s' }}>
            <MapPin size={16} className="text-obsidian-950 fill-obsidian-950" />
          </div>
          <div className="absolute -bottom-1 w-2 h-2 rotate-45 bg-amber-400" />
        </div>

        {/* Location Label */}
        <span className="mt-7 text-[11px] font-semibold tracking-wider text-gold-300 uppercase font-mono px-2 py-0.5 rounded-full bg-obsidian-950/85 border border-gold-500/30 shadow-md">
          {locationName}
        </span>
      </div>
    </div>
  );
};
