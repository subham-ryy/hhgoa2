export type PipelineStatus = 
  | 'idle'
  | 'listening'
  | 'stt_streaming'
  | 'retrieval'
  | 'ranking'
  | 'answering'
  | 'ready'
  | 'error';

export interface Passage {
  id?: string | number;
  title?: string;
  source?: string;
  score?: number;
  text?: string;
  url?: string;
  is_selected?: boolean;
}

export interface RetrievalSummary {
  tier: string;
  qa_cache_hit: boolean;
  fused_top1_score: number;
  reranked: boolean;
  passage_count: number;
  top_passages: Passage[];
  stage_ms?: Record<string, number>;
  total_ms: number;
}

export interface LatencyLedger {
  trace_id: string;
  stt_ms: number;
  guardrail_input_ms: number;
  retrieval_ms: number;
  generation_ms: number;
  guardrail_output_ms: number;
  total_ms: number;
  retrieval_stage_breakdown?: Record<string, number>;
}

export interface VoiceQueryResponse {
  trace_id: string;
  request_id: string;
  state: string;
  transcript: string;
  detected_language: string;
  stt_confidence: number;
  answer: string;
  answer_tier: 'tier1_qa_cache' | 'tier1_extractive' | 'tier2_generative' | 'abstain' | string;
  grounded: boolean;
  abstain: boolean;
  citations: string[];
  confidence: number;
  retrieval: RetrievalSummary;
  guardrail_passed: boolean;
  guardrail_reason?: string;
  latency: LatencyLedger;
  error?: string;
}

export type WSMessageType = 
  | 'interim_transcript'
  | 'final_transcript'
  | 'retrieval_started'
  | 'answer_ready'
  | 'error'
  | 'ping'
  | 'pong';

export interface WSMessage {
  type: WSMessageType;
  trace_id: string;
  payload: any;
  timestamp_ms: number;
}

export interface LanguageOption {
  code: string;
  label: string;
  nativeLabel: string;
  enabled: boolean;
}

export const SUPPORTED_LANGUAGES: LanguageOption[] = [
  { code: 'hi', label: 'Hindi', nativeLabel: 'हिंदी', enabled: true },
  { code: 'en', label: 'English', nativeLabel: 'English', enabled: true },
  { code: 'bn', label: 'Bengali', nativeLabel: 'বাংলা', enabled: true },
  { code: 'ta', label: 'Tamil', nativeLabel: 'தமிழ்', enabled: true },
  { code: 'te', label: 'Telugu', nativeLabel: 'తెలుగు', enabled: false },
  { code: 'mr', label: 'Marathi', nativeLabel: 'मराठी', enabled: false },
  { code: 'gu', label: 'Gujarati', nativeLabel: 'ગુજરાતી', enabled: false },
  { code: 'kn', label: 'Kannada', nativeLabel: 'ಕನ್ನಡ', enabled: false },
  { code: 'ml', label: 'Malayalam', nativeLabel: 'മലയാളം', enabled: false },
  { code: 'pa', label: 'Punjabi', nativeLabel: 'ਪੰਜਾਬੀ', enabled: false },
  { code: 'or', label: 'Odia', nativeLabel: 'ଓଡ଼ିଆ', enabled: false },
  { code: 'as', label: 'Assamese', nativeLabel: 'অসমীয়া', enabled: false },
  { code: 'ne', label: 'Nepali', nativeLabel: 'नेपाली', enabled: false },
  { code: 'sa', label: 'Sanskrit', nativeLabel: 'संस्कृतम्', enabled: false },
  { code: 'ur', label: 'Urdu', nativeLabel: 'اردو', enabled: false },
];
