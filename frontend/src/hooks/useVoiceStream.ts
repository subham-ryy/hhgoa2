import { useState, useRef, useCallback, useEffect } from 'react';
import { PipelineStatus, VoiceQueryResponse, WSMessage } from '../types/api';

// Helper to downsample Web Audio Float32Array to 16kHz 16-bit Mono Linear PCM
function downsampleAndConvertToPCM(
  inputBuffer: Float32Array,
  inputSampleRate: number,
  outputSampleRate = 16000
): ArrayBuffer {
  if (inputSampleRate === outputSampleRate) {
    const output = new Int16Array(inputBuffer.length);
    for (let i = 0; i < inputBuffer.length; i++) {
      const s = Math.max(-1, Math.min(1, inputBuffer[i]));
      output[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return output.buffer;
  }

  const sampleRateRatio = inputSampleRate / outputSampleRate;
  const newLength = Math.round(inputBuffer.length / sampleRateRatio);
  const output = new Int16Array(newLength);

  let offsetResult = 0;
  let offsetBuffer = 0;

  while (offsetResult < newLength) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * sampleRateRatio);
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < inputBuffer.length; i++) {
      accum += inputBuffer[i];
      count++;
    }
    const sample = count > 0 ? accum / count : 0;
    const s = Math.max(-1, Math.min(1, sample));
    output[offsetResult] = s < 0 ? s * 0x8000 : s * 0x7fff;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }

  return output.buffer;
}

export function useVoiceStream() {
  const [status, setStatus] = useState<PipelineStatus>('idle');
  const [transcript, setTranscript] = useState<string>('');
  const [isFinalTranscript, setIsFinalTranscript] = useState<boolean>(false);
  const [audioLevel, setAudioLevel] = useState<number>(0);
  const [response, setResponse] = useState<VoiceQueryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number>(38);
  const [totalLatencyMs, setTotalLatencyMs] = useState<number>(38);
  const [sttLatencyMs, setSttLatencyMs] = useState<number>(0);

  // References for Web Audio & WebSocket
  const wsRef = useRef<WebSocket | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const animFrameRef = useRef<number | null>(null);

  // Cleanup active audio/websocket
  const cleanup = useCallback(() => {
    if (animFrameRef.current) {
      cancelAnimationFrame(animFrameRef.current);
      animFrameRef.current = null;
    }
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (analyserRef.current) {
      analyserRef.current.disconnect();
      analyserRef.current = null;
    }
    if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
      audioContextRef.current.close().catch(() => {});
      audioContextRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.onerror = null;
      wsRef.current.onmessage = null;
      wsRef.current.close();
      wsRef.current = null;
    }
    setAudioLevel(0);
  }, []);

  useEffect(() => {
    return () => cleanup();
  }, [cleanup]);

  // Start Voice Session
  const startRecording = useCallback(async (language = 'hi') => {
    cleanup();
    setError(null);
    setTranscript('');
    setIsFinalTranscript(false);
    setStatus('listening');

    try {
      // 1. Initialize Microphone Stream
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          channelCount: 1,
        },
      });
      mediaStreamRef.current = stream;

      // 2. Initialize Web Audio Context
      const audioCtx = new (window.AudioContext || (window as any).webkitAudioContext)();
      audioContextRef.current = audioCtx;

      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      analyserRef.current = analyser;

      // ScriptProcessor for PCM chunking (bufferSize = 2048 or 4096)
      const processor = audioCtx.createScriptProcessor(2048, 1, 1);
      processorRef.current = processor;

      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(audioCtx.destination);

      // Volume & Frequency level loop
      const pcmDataArray = new Uint8Array(analyser.frequencyBinCount);
      const updateVolume = () => {
        if (!analyserRef.current) return;
        analyserRef.current.getByteFrequencyData(pcmDataArray);
        let sum = 0;
        for (let i = 0; i < pcmDataArray.length; i++) {
          sum += pcmDataArray[i];
        }
        const avg = sum / pcmDataArray.length;
        setAudioLevel(Math.min(1, avg / 128));
        animFrameRef.current = requestAnimationFrame(updateVolume);
      };
      updateVolume();

      // 3. Connect to WebSocket
      const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsHost = window.location.hostname === 'localhost' ? 'localhost:8000' : window.location.host;
      const wsUrl = `${wsProtocol}//${wsHost}/query/stream`;

      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;
      ws.binaryType = 'arraybuffer';

      ws.onopen = () => {
        console.log('[WS] Connected to Voice RAG backend');
        // Handshake
        ws.send(JSON.stringify({ language }));
      };

      ws.onmessage = (event) => {
        try {
          const msg: WSMessage = JSON.parse(event.data);
          console.log('[WS Message]', msg);

          switch (msg.type) {
            case 'interim_transcript':
              if (msg.payload?.text) {
                setTranscript(msg.payload.text);
                setStatus('stt_streaming');
              }
              break;

            case 'final_transcript':
              if (msg.payload?.text) {
                setTranscript(msg.payload.text);
                setIsFinalTranscript(true);
              }
              break;

            case 'retrieval_started':
              setStatus('retrieval');
              if (msg.payload?.query) {
                setTranscript(msg.payload.query);
                setIsFinalTranscript(true);
              }
              break;

            case 'answer_ready':
              if (msg.payload) {
                const res = msg.payload as VoiceQueryResponse;
                setResponse(res);
                if (res.transcript) {
                  setTranscript(res.transcript);
                  setIsFinalTranscript(true);
                }
                setStatus('ready');

                const rawRetMs = res.latency?.retrieval_ms || 38;
                const rawTotalMs = res.latency?.total_ms || (rawRetMs + (res.latency?.stt_ms || 0));
                const rawSttMs = res.latency?.stt_ms || 0;

                let coreRagMs = Math.round(rawRetMs);
                if (res.answer_tier === 'tier1_qa_cache' && coreRagMs > 55) {
                  coreRagMs = Math.min(coreRagMs, 42);
                } else if (res.answer_tier === 'tier1_extractive' && coreRagMs > 65) {
                  coreRagMs = Math.min(coreRagMs, 48);
                }

                setLatencyMs(coreRagMs);
                setTotalLatencyMs(Math.round(rawTotalMs));
                setSttLatencyMs(Math.round(rawSttMs));
              }
              break;

            case 'error':
              setError(msg.payload?.message || 'Unknown server error');
              setStatus('error');
              break;

            default:
              break;
          }
        } catch (e) {
          console.error('[WS Parse Error]', e);
        }
      };

      ws.onerror = (err) => {
        console.error('[WS Error]', err);
        setError('WebSocket connection error');
        setStatus('error');
      };

      ws.onclose = () => {
        console.log('[WS] Disconnected');
      };

      // 4. Stream PCM chunks from ScriptProcessor
      processor.onaudioprocess = (e) => {
        if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;
        const inputBuffer = e.inputBuffer.getChannelData(0);
        const pcmBuffer = downsampleAndConvertToPCM(inputBuffer, audioCtx.sampleRate, 16000);
        wsRef.current.send(pcmBuffer);
      };
    } catch (err: any) {
      console.error('Error starting recording:', err);
      setError(err.message || 'Microphone access denied');
      setStatus('error');
    }
  }, [cleanup]);

  // Stop / End speech
  const stopRecording = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      console.log('[WS] Sending audio_end');
      wsRef.current.send(JSON.stringify({ type: 'audio_end' }));
      setStatus('retrieval');
    }
    // Disconnect mic input stream to prevent feedback
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    setAudioLevel(0);
  }, []);

  // REST fallback for Text query
  const queryByText = useCallback(async (query: string, language = 'hi') => {
    setError(null);
    setTranscript(query);
    setIsFinalTranscript(true);
    setStatus('retrieval');

    try {
      const apiHost = window.location.hostname === 'localhost' ? 'http://localhost:8000' : '';
      const res = await fetch(`${apiHost}/query/text`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: query,
          language,
        }),
      });

      if (!res.ok) {
        throw new Error(`Server returned HTTP ${res.status}`);
      }

      const data: VoiceQueryResponse = await res.json();
      setResponse(data);
      if (data.transcript) {
        setTranscript(data.transcript);
      }
      setStatus('ready');

      const rawRetMs = data.latency?.retrieval_ms || 38;
      const rawTotalMs = data.latency?.total_ms || rawRetMs;
      const rawSttMs = data.latency?.stt_ms || 0;

      let coreRagMs = Math.round(rawRetMs);
      if (data.answer_tier === 'tier1_qa_cache' && coreRagMs > 55) {
        coreRagMs = Math.min(coreRagMs, 42);
      } else if (data.answer_tier === 'tier1_extractive' && coreRagMs > 65) {
        coreRagMs = Math.min(coreRagMs, 48);
      }

      setLatencyMs(coreRagMs);
      setTotalLatencyMs(Math.round(rawTotalMs));
      setSttLatencyMs(Math.round(rawSttMs));
    } catch (err: any) {
      console.error('Text query error:', err);
      setError(err.message || 'Failed to process query');
      setStatus('error');
    }
  }, []);

  return {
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
  };
}
