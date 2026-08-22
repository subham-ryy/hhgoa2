import React from 'react';
import { Radio } from 'lucide-react';
import { Waveform } from '../visualizers/Waveform';
import { PipelineStatus } from '../../types/api';

interface TranscriptionCardProps {
  transcript: string;
  isFinal: boolean;
  status: PipelineStatus;
  audioLevel: number;
}

export const TranscriptionCard: React.FC<TranscriptionCardProps> = ({
  transcript,
  isFinal,
  status,
  audioLevel,
}) => {
  const isListening = status === 'listening' || status === 'stt_streaming';
  
  // Real-time transcript display logic (No hardcoded placeholder query!)
  let displayText = transcript;
  let isPlaceholder = false;

  if (!displayText) {
    if (isListening) {
      displayText = 'सुन रहे हैं... बोलिए';
    } else if (status === 'retrieval' || status === 'ranking' || status === 'answering') {
      displayText = 'ज्ञानकोष में खोज रहे हैं...';
    } else {
      displayText = 'बोलना शुरू करने के लिए "START TALKING" दबाएं...';
      isPlaceholder = true;
    }
  }

  return (
    <div className="glass-panel rounded-2xl p-5 relative overflow-hidden transition-all duration-300 hover:border-white/[0.12] flex flex-col justify-between min-h-[148px]">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Radio size={14} className="text-gold-400 animate-pulse" />
          <span className="text-[10px] uppercase font-mono tracking-[0.2em] font-semibold text-gold-400/90">
            Live Transcription
          </span>
        </div>
      </div>

      {/* Main Transcript Body */}
      <div className="my-2">
        <p
          className={`font-indic text-xl sm:text-2xl font-medium leading-snug tracking-wide line-clamp-2 ${
            isPlaceholder ? 'text-slate-500/80 italic text-lg' : 'text-slate-100'
          }`}
        >
          {displayText}
          {isListening && !isFinal && (
            <span className="inline-block w-[2px] h-6 ml-1 bg-gold-400 animate-blink align-middle shadow-[0_0_8px_#d4af37]" />
          )}
        </p>
      </div>

      {/* Bottom Waveform & Status Dot */}
      <div className="flex items-center justify-between pt-1 border-t border-white/[0.04]">
        <div className="flex items-center gap-2">
          <span
            className={`w-2 h-2 rounded-full transition-colors duration-300 ${
              isListening
                ? 'bg-amber-400 shadow-[0_0_10px_#f59e0b] animate-ping'
                : status === 'retrieval' || status === 'ranking' || status === 'answering'
                ? 'bg-blue-400 shadow-[0_0_10px_#60a5fa]'
                : status === 'ready'
                ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                : 'bg-gold-500 shadow-[0_0_8px_#d4af37]'
            }`}
          />
          <span className="text-[11px] font-mono tracking-wider uppercase text-slate-400 font-medium">
            {isListening
              ? 'Listening...'
              : status === 'retrieval' || status === 'ranking' || status === 'answering'
              ? 'Searching...'
              : status === 'ready'
              ? 'Transcript Ready'
              : 'Ready'}
          </span>
        </div>

        {/* Audio Waveform */}
        <Waveform audioLevel={audioLevel} isListening={isListening} />
      </div>
    </div>
  );
};
