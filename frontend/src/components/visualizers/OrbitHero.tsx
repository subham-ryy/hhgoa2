import React, { useEffect, useRef } from 'react';

// ─────────────────────────────────────────────────────────────────────────────
// 🎛️ 3D ORBIT VIDEO POSITION & SIZE CONTROLS (Tweak these anytime!)
// ─────────────────────────────────────────────────────────────────────────────
export const ORBIT_CONFIG = {
  width: 780,        // Width in pixels (e.g. 700 to 950)
  topOffset: 40,    // Move UP (negative) or DOWN (positive)
  leftOffset: 25,    // Shift LEFT (negative) or RIGHT (positive)
  scale: 1.15,       // Overall scale multiplier
};

interface OrbitHeroProps {
  audioLevel: number;
  isListening: boolean;
}

export const OrbitHero: React.FC<OrbitHeroProps> = ({ audioLevel, isListening }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  // Auto-play video on mount
  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = 1.0;
      videoRef.current.play().catch(() => { });
    }
  }, []);

  // Animated satellite particles on orbital arcs
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId: number;
    let angle = 0;

    const particles = [
      { radiusX: 260, radiusY: 120, speed: 0.007, size: 2.5, color: '#f6d56d', offset: 0 },
      { radiusX: 320, radiusY: 150, speed: -0.005, size: 3.5, color: '#d4af37', offset: Math.PI / 2.5 },
      { radiusX: 380, radiusY: 180, speed: 0.004, size: 2.0, color: '#fff5db', offset: Math.PI },
      { radiusX: 440, radiusY: 210, speed: -0.003, size: 3.0, color: '#e5c158', offset: (Math.PI * 4) / 3 },
    ];

    const render = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const centerX = canvas.width / 2;
      const centerY = canvas.height / 2;

      // Draw delicate elliptical orbital lines
      particles.forEach((p) => {
        ctx.beginPath();
        ctx.ellipse(centerX, centerY, p.radiusX, p.radiusY, -Math.PI / 10, 0, 2 * Math.PI);
        ctx.strokeStyle = 'rgba(212, 175, 55, 0.06)';
        ctx.lineWidth = 0.8;
        ctx.stroke();
      });

      // Draw moving satellites
      particles.forEach((p) => {
        const currentAngle = angle * p.speed * (isListening ? 1.6 : 1.0) + p.offset;
        const rot = -Math.PI / 10;
        const rawX = p.radiusX * Math.cos(currentAngle);
        const rawY = p.radiusY * Math.sin(currentAngle);

        const x = centerX + rawX * Math.cos(rot) - rawY * Math.sin(rot);
        const y = centerY + rawX * Math.sin(rot) + rawY * Math.cos(rot);

        ctx.beginPath();
        ctx.arc(x, y, p.size * (1 + audioLevel * 1.2), 0, 2 * Math.PI);
        ctx.fillStyle = p.color;
        ctx.shadowColor = '#d4af37';
        ctx.shadowBlur = 10;
        ctx.fill();
        ctx.shadowBlur = 0;
      });

      angle += 1;
      animId = requestAnimationFrame(render);
    };

    render();
    return () => cancelAnimationFrame(animId);
  }, [audioLevel, isListening]);

  return (
    <div className="relative flex items-center justify-between w-full h-[380px] select-none pointer-events-none">
      {/* Left Text Block */}
      <div className="z-10 max-w-sm space-y-4 pointer-events-auto pl-4">
        {/* Voice Mode Capsule Pill */}
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/[0.04] border border-white/[0.08] backdrop-blur-md">
          <span className="text-[10px] uppercase font-mono tracking-widest text-slate-300 font-medium">
            VOICE MODE
          </span>
          <span className="w-1.5 h-1.5 rounded-full bg-gold-400 shadow-[0_0_8px_#d4af37] animate-pulse" />
        </div>

        {/* 3-Line Bold Title */}
        <div className="space-y-0.5">
          <h1 className="text-4xl sm:text-5xl font-normal tracking-tight text-white font-serif leading-tight">
            Speak.
          </h1>
          <h1 className="text-4xl sm:text-5xl font-normal tracking-tight text-white font-serif leading-tight">
            Retrieve.
          </h1>
          <h1 className="text-4xl sm:text-5xl font-normal tracking-tight bg-gradient-to-r from-[#ffe8a3] via-[#d4af37] to-[#b88b1f] bg-clip-text text-transparent font-serif leading-tight drop-shadow-[0_2px_18px_rgba(212,175,55,0.45)]">
            Know.
          </h1>
        </div>

        {/* Subtitle */}
        <p className="text-xs text-slate-400 leading-relaxed font-sans max-w-[260px]">
          Hacker House Goa understands Indic voices and retrieves what matters.
        </p>
      </div>

      {/* Center 3D Cosmic Orbit Video Visualizer */}
      <div
        className="relative flex-1 h-full flex items-center justify-center pointer-events-none"
        style={{
          transform: `translate(${ORBIT_CONFIG.leftOffset}px, ${ORBIT_CONFIG.topOffset}px)`,
        }}
      >
        {/* Ambient Gold Core Glow */}
        <div
          className="absolute w-96 h-96 rounded-full bg-gold-500/15 blur-3xl pointer-events-none transition-all duration-300"
          style={{
            transform: `scale(${1 + audioLevel * 0.5})`,
            opacity: 0.55 + audioLevel * 0.4,
          }}
        />

        {/* Canvas Particle Overlay */}
        <canvas
          ref={canvasRef}
          width={800}
          height={450}
          className="absolute inset-0 z-10 pointer-events-none"
        />

        {/* 3D Orbit Video Element */}
        <div
          className="relative z-0 transition-transform duration-700 ease-out flex items-center justify-center"
          style={{
            transform: `scale(${ORBIT_CONFIG.scale * (1 + audioLevel * 0.04)})`,
          }}
        >
          <video
            ref={videoRef}
            src="/orbit_vid.mp4"
            autoPlay
            loop
            muted
            playsInline
            style={{
              width: `${ORBIT_CONFIG.width}px`,
              mixBlendMode: 'screen',
            }}
            className="max-w-none h-auto object-contain drop-shadow-[0_25px_50px_rgba(0,0,0,0.95)]"
          />
        </div>
      </div>
    </div>
  );
};
