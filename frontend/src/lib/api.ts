import { ChatResponse } from '@/types/chat';

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? '';

export interface SymptomItem {
  key: string;
  label: string;
}

export interface SymptomsResponse {
  symptoms: SymptomItem[];
}

export async function fetchSymptoms(): Promise<SymptomsResponse> {
  const res = await fetch(`${API_BASE}/api/symptoms`);
  if (!res.ok) throw new Error('Failed to fetch symptoms');
  return res.json();
}

export async function createSession(): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/api/session`);
  if (!res.ok) throw new Error('Failed to create session');
  return res.json();
}

export async function sendMessage(
  sessionId: string,
  message: string,
): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, message }),
  });
  if (!res.ok) throw new Error('Failed to send message');
  return res.json();
}
