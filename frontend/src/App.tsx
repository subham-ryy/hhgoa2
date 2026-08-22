import { useState } from 'react';
import { Sidebar } from './components/layout/Sidebar';
import { BottomDock } from './components/layout/BottomDock';
import { OrbitHero } from './components/visualizers/OrbitHero';
import { TranscriptionCard } from './components/cards/TranscriptionCard';
import { RetrievalStatusCard } from './components/cards/RetrievalStatusCard';
import { AnswerCard } from './components/cards/AnswerCard';
import { TopSourcesCard } from './components/cards/TopSourcesCard';
import { SourcesDrawer } from './components/modals/SourcesDrawer';
import { useVoiceStream } from './hooks/useVoiceStream';
import { Send } from 'lucide-react';

export function App() {
  const [activeTab, setActiveTab] = useState('ask');
  const [selectedLanguage, setSelectedLanguage] = useState('hi');
  const [inputMode, setInputMode] = useState<'voice' | 'text'>('voice');
  const [engine, setEngine] = useState('Hybrid RAG');
  const [isSourcesOpen, setIsSourcesOpen] = useState(false);
  const [textInput, setTextInput] = useState('');

  // Voice stream controller hook
  const {
    status,
    transcript,
    isFinalTranscript,
    audioLevel,
    response,
    error,
    latencyMs,
    totalLatencyMs,
    sttLatencyMs,
    startRecording,
    stopRecording,
    queryByText,
  } = useVoiceStream();

  const isListening = status === 'listening' || status === 'stt_streaming';

  const handleToggleSession = () => {
    if (isListening) {
      stopRecording();
    } else {
      startRecording(selectedLanguage);
    }
  };

  const handleTextSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!textInput.trim()) return;
    queryByText(textInput.trim(), selectedLanguage);
    setTextInput('');
  };

  return (
    <div className="relative w-screen h-screen overflow-hidden flex flex-col justify-between bg-[#060709] text-slate-100 select-none">
      {/* Full Canvas Background Graphic Asset (bg.png) */}
      <div
        className="absolute inset-0 bg-cover bg-center bg-no-repeat pointer-events-none z-0 opacity-95"
        style={{
          backgroundImage: 'url(/bg.png)',
        }}
      />

      {/* Error Toast if any */}
      {error && (
        <div className="absolute top-4 right-8 z-50 px-4 py-2 rounded-xl bg-red-950/90 border border-red-500/40 text-red-200 text-xs font-mono shadow-2xl flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-red-500 animate-ping" />
          <span>{error}</span>
        </div>
      )}

      {/* Main Layout Body (Takes available viewport height above bottom dock) */}
      <div className="relative z-10 flex flex-1 min-h-0 w-full overflow-hidden">
        {/* Left Transparent Sidebar */}
        <Sidebar activeTab={activeTab} setActiveTab={setActiveTab} />

        {/* Center / Right Content Stage */}
        <main className="relative flex-1 h-full px-6 py-2.5 overflow-y-auto max-w-[1560px] mx-auto w-full flex flex-col justify-between">
          {/* ══════════════════════════════════════════════════════════════════════
              DESKTOP CINEMATIC ART-DIRECTED LAYOUT (lg: and above)
              ══════════════════════════════════════════════════════════════════════ */}
          <div className="hidden lg:grid grid-cols-12 gap-6 h-full w-full items-stretch py-1">
            {/* ──────── LEFT STAGE (Cols 1-7): Hero + Central Orbit + Answer Card ──────── */}
            <div className="col-span-7 flex flex-col justify-between h-full relative pr-2">
              {/* Top/Center: Hero Headline + 3D Orbit Disk Video */}
              <div className="relative z-10 pt-1">
                <OrbitHero audioLevel={audioLevel} isListening={isListening} />
              </div>

              {/* Text Input Mode Bar (if Text Mode Active) */}
              {inputMode === 'text' && (
                <form
                  onSubmit={handleTextSubmit}
                  className="w-full max-w-xl mx-auto my-1 flex items-center gap-2 p-1.5 rounded-2xl glass-panel border border-gold-500/30 shadow-[0_0_20px_rgba(212,175,55,0.15)] z-30"
                >
                  <input
                    type="text"
                    value={textInput}
                    onChange={(e) => setTextInput(e.target.value)}
                    placeholder="Type your question in Hindi (e.g. महाराष्ट्र की राजधानी क्या है?)..."
                    className="flex-1 px-4 py-2 bg-transparent text-sm text-slate-100 placeholder-slate-500 focus:outline-none font-indic"
                  />
                  <button
                    type="submit"
                    className="p-2.5 rounded-xl bg-gold-500/20 hover:bg-gold-500/30 text-gold-300 transition-colors cursor-pointer"
                  >
                    <Send size={16} />
                  </button>
                </form>
              )}

              {/* Bottom: Answer Card (Wide, solid obsidian, 3D map on right) */}
              <div
                className="relative z-20 pb-1 transform hover:scale-[1.005] transition-transform duration-300"
                style={{
                  transform: 'rotate(0.35deg)',
                }}
              >
                <AnswerCard
                  answerText={response?.answer}
                  onOpenSources={() => setIsSourcesOpen(true)}
                />
              </div>
            </div>

            {/* ──────── RIGHT STAGE (Cols 8-12): 3 Cleanly Stacked Information Cards ──────── */}
            <div className="col-span-5 flex flex-col justify-between h-full space-y-2.5 pl-2 z-20">
              {/* 1. Live Transcription Card (Upper Right, slight -0.8° tilt) */}
              <div
                className="transition-transform duration-300"
                style={{
                  transform: 'rotate(-0.8deg)',
                }}
              >
                <TranscriptionCard
                  transcript={transcript}
                  isFinal={isFinalTranscript}
                  status={status}
                  audioLevel={audioLevel}
                />
              </div>

              {/* 2. Retrieval Status Card (Middle Right, 4 steps + 87ms luminous sphere) */}
              <div
                className="transition-transform duration-300 -ml-2"
                style={{
                  transform: 'rotate(0.25deg)',
                }}
              >
                <RetrievalStatusCard
                  status={status}
                  latencyMs={latencyMs}
                  totalLatencyMs={totalLatencyMs}
                  sttLatencyMs={sttLatencyMs}
                />
              </div>

              {/* 3. Top Sources Card (Bottom Right, 01/02/03 citations + view all) */}
              <div
                className="transition-transform duration-300"
                style={{
                  transform: 'rotate(-0.2deg)',
                }}
              >
                <TopSourcesCard
                  passages={response?.retrieval?.top_passages}
                  onViewAll={() => setIsSourcesOpen(true)}
                />
              </div>
            </div>
          </div>

          {/* ══════════════════════════════════════════════════════════════════════
              MOBILE & TABLET RESPONSIVE FALLBACK (< lg)
              ══════════════════════════════════════════════════════════════════════ */}
          <div className="lg:hidden flex flex-col gap-6 pb-12">
            <OrbitHero audioLevel={audioLevel} isListening={isListening} />

            {inputMode === 'text' && (
              <form
                onSubmit={handleTextSubmit}
                className="w-full flex items-center gap-2 p-1.5 rounded-2xl glass-panel border border-gold-500/30"
              >
                <input
                  type="text"
                  value={textInput}
                  onChange={(e) => setTextInput(e.target.value)}
                  placeholder="Type question in Hindi..."
                  className="flex-1 px-3 py-2 bg-transparent text-xs text-slate-100 focus:outline-none"
                />
                <button type="submit" className="p-2 rounded-xl bg-gold-500/20 text-gold-300">
                  <Send size={14} />
                </button>
              </form>
            )}

            <TranscriptionCard
              transcript={transcript}
              isFinal={isFinalTranscript}
              status={status}
              audioLevel={audioLevel}
            />

            <RetrievalStatusCard
              status={status}
              latencyMs={latencyMs}
              totalLatencyMs={totalLatencyMs}
              sttLatencyMs={sttLatencyMs}
            />

            <AnswerCard
              answerText={response?.answer}
              onOpenSources={() => setIsSourcesOpen(true)}
            />

            <TopSourcesCard
              passages={response?.retrieval?.top_passages}
              onViewAll={() => setIsSourcesOpen(true)}
            />
          </div>
        </main>
      </div>

      {/* Bottom Control Dock (Always Fully Visible at Bottom of Screen) */}
      <BottomDock
        status={status}
        selectedLanguage={selectedLanguage}
        setSelectedLanguage={setSelectedLanguage}
        inputMode={inputMode}
        setInputMode={setInputMode}
        engine={engine}
        setEngine={setEngine}
        onToggleSession={handleToggleSession}
      />

      {/* Sources Detail Modal / Drawer */}
      <SourcesDrawer
        isOpen={isSourcesOpen}
        onClose={() => setIsSourcesOpen(false)}
        response={response}
      />
    </div>
  );
}

export default App;
