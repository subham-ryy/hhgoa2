import React, { useEffect, useRef } from 'react';

interface WaveformProps {
  audioLevel: number;
  isListening: boolean;
}

export const Waveform: React.FC<WaveformProps> = ({ audioLevel, isListening }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId: number;
    let phase = 0;

    const render = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const width = canvas.width;
      const height = canvas.height;
      const centerY = height / 2;

      const bars = 28;
      const barWidth = 3;
      const gap = (width - bars * barWidth) / (bars - 1);

      for (let i = 0; i < bars; i++) {
        const x = i * (barWidth + gap);
        // Distance from center for tapered bell shape
        const distFromCenter = Math.abs(i - bars / 2) / (bars / 2);
        const envelope = Math.max(0.1, 1 - distFromCenter * distFromCenter);

        // Sinusoidal wave height calculation
        const wave = Math.sin(phase + i * 0.35) * Math.cos(phase * 0.5 + i * 0.2);
        const dynamicMultiplier = isListening ? (0.2 + audioLevel * 1.8) : 0.15;
        const barHeight = Math.max(4, Math.abs(wave) * height * 0.75 * envelope * dynamicMultiplier + 3);

        const y = centerY - barHeight / 2;

        // Gradient for bars
        const gradient = ctx.createLinearGradient(0, y, 0, y + barHeight);
        gradient.addColorStop(0, '#fde5a8');
        gradient.addColorStop(0.5, '#d4af37');
        gradient.addColorStop(1, '#946a16');

        ctx.fillStyle = gradient;
        ctx.beginPath();
        ctx.roundRect(x, y, barWidth, barHeight, 2);
        ctx.fill();

        // Subtle glow on top bars when active
        if (isListening && audioLevel > 0.1) {
          ctx.shadowColor = 'rgba(212, 175, 55, 0.4)';
          ctx.shadowBlur = 6;
        } else {
          ctx.shadowBlur = 0;
        }
      }

      phase += isListening ? 0.12 : 0.03;
      animId = requestAnimationFrame(render);
    };

    render();
    return () => cancelAnimationFrame(animId);
  }, [audioLevel, isListening]);

  return (
    <canvas
      ref={canvasRef}
      width={160}
      height={32}
      className="shrink-0 pointer-events-none"
    />
  );
};
