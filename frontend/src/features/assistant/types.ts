export type AssistantProviderKind =
  | 'disabled'
  | 'openai_compatible'
  | 'ollama'
  | 'anthropic'
  | 'gemini';

export type AssistantProviderMode =
  | 'grounded_deterministic'
  | 'external_llm'
  | 'unavailable_provider';

export interface AssistantProviderInfo {
  provider: AssistantProviderKind;
  configured: boolean;
  model: string | null;
  mode: AssistantProviderMode;
  external_sharing_allowed: boolean;
  disclosure: string;
}

export interface AssistantJobContextOption {
  id: string;
  label: string;
  status: string;
  counting_mode: string | null;
}

export interface AssistantCameraContextOption {
  id: string;
  label: string;
  state: string;
  source_kind: string;
}

export interface AssistantRecordingContextOption {
  id: string;
  label: string;
  camera_id: string | null;
  media_state: string;
}

export interface AssistantScenarioContextOption {
  id: string;
  label: string;
  revision: number;
}

export interface AssistantAvailableContexts {
  jobs: AssistantJobContextOption[];
  cameras: AssistantCameraContextOption[];
  recordings: AssistantRecordingContextOption[];
  scenarios: AssistantScenarioContextOption[];
}

export interface AssistantContextResponse {
  provider: AssistantProviderInfo;
  available_contexts: AssistantAvailableContexts;
  suggested_questions: string[];
  disclosures: string[];
}

export interface AssistantQueryRequest {
  question: string;
  conversation_id?: string | null;
  job_id?: string | null;
  session_id?: string | null;
  camera_id?: string | null;
  scenario_id?: string | null;
  allow_external_provider?: boolean;
}

export type EpistemicTag =
  | 'measured'
  | 'estimated'
  | 'historical'
  | 'experimental'
  | 'synthetic'
  | 'system_health'
  | 'limitation';

export interface AssistantSection {
  heading: string;
  epistemic_tag: EpistemicTag;
  content: string;
  bullets: string[];
}

export type CitationSourceKind =
  | 'job'
  | 'camera'
  | 'recording'
  | 'queue'
  | 'incident'
  | 'predictive'
  | 'simulation'
  | 'system_health';

export interface AssistantCitation {
  source_kind: CitationSourceKind;
  source_id: string;
  label: string;
  epistemic_tag: string;
  timestamp_s: number | null;
  occurred_at: number | null;
  workspace_path: string;
  excerpt: string;
}

export type EvidenceStatus =
  | 'grounded'
  | 'partial'
  | 'insufficient_evidence'
  | 'access_denied';

export type AssistantDeliveryStatus =
  | 'not_attempted'
  | 'transmission_attempted'
  | 'transmission_confirmed'
  | 'unknown_delivery';

export interface AssistantProviderUsed {
  provider: string;
  mode: 'grounded_deterministic' | 'external_llm' | 'provider_error';
  model: string | null;
  external_data_shared: boolean;
  delivery_status?: AssistantDeliveryStatus;
  disclosure: string;
}

export interface AssistantQueryResponse {
  conversation_id: string;
  turn_id: string;
  created_at: number;
  answer_summary: string;
  sections: AssistantSection[];
  citations: AssistantCitation[];
  evidence_status: EvidenceStatus;
  provider_used: AssistantProviderUsed;
  limitations: string[];
  warnings: string[];
}

export interface AssistantConversationContextRef {
  job_id?: string | null;
  session_id?: string | null;
  camera_id?: string | null;
  scenario_id?: string | null;
  allow_external_provider?: boolean;
  [key: string]: unknown;
}

export interface AssistantConversationTurn {
  turn_id: string;
  created_at: number;
  question: string;
  context: AssistantConversationContextRef | null;
  response: AssistantQueryResponse;
}

export interface AssistantConversationResponse {
  conversation_id: string;
  created_at: number;
  updated_at: number;
  turns: AssistantConversationTurn[];
}
