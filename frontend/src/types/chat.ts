export type MessageType = 'message' | 'options' | 'yesno' | 'result' | 'error';

export interface SeverityInfo {
  level: 'high' | 'moderate' | 'unknown';
  score: number;
  message: string;
}

export interface DiagnosisResult {
  primary_disease: string;
  primary_description: string;
  second_disease: string | null;
  second_description: string | null;
  precautions: string[];
  severity: SeverityInfo;
  confidence: number;
  symptoms_confirmed: string[];
  days: number;
}

export interface ChatResponse {
  session_id: string;
  type: MessageType;
  messages: string[];
  options?: string[];
  result?: DiagnosisResult;
}

export interface ChatMessage {
  id: string;
  role: 'bot' | 'user';
  text: string;
}
