import { apiClient } from '../../api/client';
import type {
  AssistantContextResponse,
  AssistantConversationResponse,
  AssistantQueryRequest,
  AssistantQueryResponse,
} from './types';

export function getAssistantContext(signal?: AbortSignal): Promise<AssistantContextResponse> {
  return apiClient.get<AssistantContextResponse>('/api/assistant/context', signal);
}

export function queryAssistant(
  payload: AssistantQueryRequest,
  signal?: AbortSignal,
): Promise<AssistantQueryResponse> {
  return apiClient.post<AssistantQueryResponse>('/api/assistant/query', payload, undefined, signal);
}

export function getAssistantConversation(
  conversationId: string,
  signal?: AbortSignal,
): Promise<AssistantConversationResponse> {
  return apiClient.get<AssistantConversationResponse>(
    `/api/assistant/conversations/${encodeURIComponent(conversationId)}`,
    signal,
  );
}

export function resetAssistantConversation(
  conversationId: string,
  signal?: AbortSignal,
): Promise<void> {
  return apiClient.delete<void>(
    `/api/assistant/conversations/${encodeURIComponent(conversationId)}`,
    signal,
  );
}
