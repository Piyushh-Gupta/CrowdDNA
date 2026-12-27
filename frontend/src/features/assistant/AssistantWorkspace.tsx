import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { StatusBadge, type StatusVariant } from '../../components/ui/StatusBadge';
import {
  getAssistantContext,
  getAssistantConversation,
  queryAssistant,
  resetAssistantConversation,
} from './api';
import type {
  AssistantCitation,
  AssistantContextResponse,
  AssistantConversationContextRef,
  AssistantConversationTurn,
  AssistantDeliveryStatus,
  AssistantProviderInfo,
  AssistantProviderUsed,
  AssistantQueryRequest,
  EpistemicTag,
  EvidenceStatus,
} from './types';
import './assistant.css';

const MAX_QUESTION_LENGTH = 1500;

const EPISTEMIC_LABELS: Record<EpistemicTag, string> = {
  measured: 'Measured',
  estimated: 'Estimated',
  historical: 'Historical',
  experimental: 'Experimental',
  synthetic: 'Synthetic',
  system_health: 'System health',
  limitation: 'Limitation',
};

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

function errorMessage(error: unknown, fallback: string): string {
  if (error instanceof Error && error.message.trim()) return error.message;
  return fallback;
}

function isSafeInternalPath(path: string): boolean {
  return (
    typeof path === 'string' &&
    path.startsWith('/') &&
    !path.startsWith('//') &&
    !path.startsWith('/\\') &&
    !path.includes('\r') &&
    !path.includes('\n') &&
    !path.includes('\0')
  );
}

function formatTimestamp(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '';
  const ms = value > 1e12 ? value : value * 1000;
  return new Date(ms).toLocaleString();
}

function formatSeconds(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return '';
  return Number.isInteger(seconds) ? `${seconds}s` : `${seconds.toFixed(1)}s`;
}

function providerModeBadge(
  mode: AssistantProviderInfo['mode'] | AssistantProviderUsed['mode'],
  allowExternalOptIn?: boolean,
  externalSharingAllowed?: boolean,
): { label: string; variant: StatusVariant } {
  if (mode === 'unavailable_provider' || mode === 'provider_error') {
    return { label: 'Provider fallback/error', variant: 'warning' };
  }
  if (externalSharingAllowed && allowExternalOptIn) {
    return { label: 'External LLM opt-in', variant: 'info' };
  }
  if (mode === 'external_llm' && externalSharingAllowed !== false && allowExternalOptIn !== false) {
    return { label: 'External LLM opt-in', variant: 'info' };
  }
  return { label: 'Grounded local synthesis', variant: 'safe' };
}

function resolveDeliveryStatus(providerUsed: AssistantProviderUsed): AssistantDeliveryStatus {
  if (providerUsed.delivery_status) {
    return providerUsed.delivery_status;
  }
  if (providerUsed.mode === 'provider_error') {
    return 'unknown_delivery';
  }
  if (providerUsed.external_data_shared) {
    return 'transmission_confirmed';
  }
  return 'not_attempted';
}

function providerDeliveryDisplay(providerUsed: AssistantProviderUsed): {
  status: AssistantDeliveryStatus;
  label: string;
  variant: StatusVariant;
  sharingText: string;
  footerNotice: string | null;
} {
  const status = resolveDeliveryStatus(providerUsed);
  const isLoopbackOllama = providerUsed.provider === 'ollama' && !providerUsed.external_data_shared;
  if (status === 'not_attempted' && !providerUsed.external_data_shared) {
    return {
      status,
      label: 'Not attempted',
      variant: 'safe',
      sharingText: 'Local only',
      footerNotice: null,
    };
  }
  if (status === 'transmission_confirmed') {
    if (isLoopbackOllama) {
      return {
        status,
        label: 'Loopback confirmed',
        variant: 'info',
        sharingText: 'Loopback Ollama only',
        footerNotice: null,
      };
    }
    return {
      status,
      label: 'Transmission confirmed',
      variant: 'info',
      sharingText: 'Scoped summary shared externally',
      footerNotice:
        providerUsed.mode === 'provider_error'
          ? 'External transmission was confirmed before local fallback was selected; scoped summary data left the host.'
          : null,
    };
  }
  if (status === 'transmission_attempted') {
    if (isLoopbackOllama) {
      return {
        status,
        label: 'Loopback attempted',
        variant: 'warning',
        sharingText: 'Loopback Ollama fallback',
        footerNotice:
          'Localhost Ollama request returned an unusable response before fallback; evidence remained on loopback.',
      };
    }
    return {
      status,
      label: 'Transmission attempted',
      variant: 'warning',
      sharingText: 'External transmission attempted',
      footerNotice:
        'External transmission to the provider was attempted before fallback; scoped summary data may have left the host.',
    };
  }
  if (status === 'unknown_delivery') {
    if (isLoopbackOllama) {
      return {
        status,
        label: 'Loopback unknown',
        variant: 'warning',
        sharingText: 'Loopback Ollama fallback',
        footerNotice:
          'Localhost Ollama delivery state is unknown after timeout/error; evidence remained on loopback.',
      };
    }
    return {
      status,
      label: 'Unknown delivery',
      variant: 'warning',
      sharingText: 'External delivery unknown',
      footerNotice:
        'External delivery status is unknown; scoped summary data may have been transmitted to the provider.',
    };
  }
  return {
    status,
    label: 'Not attempted',
    variant: 'warning',
    sharingText: 'Scoped summary shared',
    footerNotice: null,
  };
}

function evidenceBadge(status: EvidenceStatus): { label: string; variant: StatusVariant } {
  switch (status) {
    case 'grounded':
      return { label: 'Grounded', variant: 'safe' };
    case 'partial':
      return { label: 'Partial', variant: 'warning' };
    case 'insufficient_evidence':
      return { label: 'Insufficient evidence', variant: 'warning' };
    case 'access_denied':
      return { label: 'Access denied', variant: 'critical' };
  }
}

function epistemicDisplay(tag: string): { label: string; className: string } {
  const normalized = tag.trim().toLowerCase() as EpistemicTag;
  if (normalized in EPISTEMIC_LABELS) {
    return {
      label: EPISTEMIC_LABELS[normalized],
      className: `epistemic-badge epistemic-${normalized}`,
    };
  }
  return {
    label: tag,
    className: 'epistemic-badge epistemic-historical',
  };
}

function summarizeTurnContext(ctx: AssistantConversationContextRef | null): string[] {
  if (!ctx) return [];
  const pills: string[] = [];
  if (ctx.job_id) pills.push(`Job: ${ctx.job_id}`);
  if (ctx.camera_id) pills.push(`Camera: ${ctx.camera_id}`);
  if (ctx.session_id) pills.push(`Recording: ${ctx.session_id}`);
  if (ctx.scenario_id) pills.push(`Synthetic scenario: ${ctx.scenario_id}`);
  if (ctx.allow_external_provider) pills.push('External LLM opt-in');
  return pills;
}

function CitationCard({ citation }: { citation: AssistantCitation }) {
  const tagMeta = epistemicDisplay(citation.epistemic_tag);
  const safeLink = isSafeInternalPath(citation.workspace_path);
  const timeLabel = formatSeconds(citation.timestamp_s);
  const occurredLabel = formatTimestamp(citation.occurred_at);

  return (
    <li className="assistant-citation-card">
      <div className="assistant-citation-top">
        {safeLink ? (
          <Link className="assistant-citation-link" to={citation.workspace_path}>
            {citation.label}
          </Link>
        ) : (
          <span className="assistant-citation-link">{citation.label}</span>
        )}
        <div className="assistant-citation-meta">
          <span className={tagMeta.className}>{tagMeta.label}</span>
          <span>{citation.source_kind}</span>
          {timeLabel && <span>t = {timeLabel}</span>}
          {occurredLabel && <span>{occurredLabel}</span>}
        </div>
      </div>
      {citation.excerpt && <p className="assistant-citation-excerpt">{citation.excerpt}</p>}
    </li>
  );
}

export function AssistantWorkspace() {
  const [searchParams] = useSearchParams();
  const initialConversationParam = searchParams.get('conversation_id');

  const [context, setContext] = useState<AssistantContextResponse | null>(null);
  const [contextLoading, setContextLoading] = useState(true);
  const [contextError, setContextError] = useState('');
  const [contextRefreshTick, setContextRefreshTick] = useState(0);

  const [jobId, setJobId] = useState('');
  const [cameraId, setCameraId] = useState('');
  const [sessionId, setSessionId] = useState('');
  const [scenarioId, setScenarioId] = useState('');
  const [allowExternalProvider, setAllowExternalProvider] = useState(false);

  const [question, setQuestion] = useState('');
  const [conversationId, setConversationId] = useState<string | null>(initialConversationParam);
  const [turns, setTurns] = useState<AssistantConversationTurn[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [queryError, setQueryError] = useState('');
  const [statusNotice, setStatusNotice] = useState('');

  const queryControllerRef = useRef<AbortController | null>(null);
  const resetControllerRef = useRef<AbortController | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    setContextLoading(true);
    setContextError('');

    getAssistantContext(controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return;
        setContext(data);
        if (!data.provider.external_sharing_allowed) {
          setAllowExternalProvider(false);
        }
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted || isAbortError(error)) return;
        setContextError(
          errorMessage(error, 'Unable to load assistant context and provider capabilities.'),
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setContextLoading(false);
        }
      });

    return () => controller.abort();
  }, [contextRefreshTick]);

  useEffect(() => {
    if (!initialConversationParam) return;
    const controller = new AbortController();
    getAssistantConversation(initialConversationParam, controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return;
        setConversationId(data.conversation_id);
        setTurns(data.turns);
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted || isAbortError(error)) return;
        setQueryError(errorMessage(error, 'Unable to load existing conversation.'));
      });
    return () => controller.abort();
  }, [initialConversationParam]);

  useEffect(() => {
    return () => {
      queryControllerRef.current?.abort();
      resetControllerRef.current?.abort();
    };
  }, []);

  const hasSelectedContext = Boolean(jobId || cameraId || sessionId || scenarioId);

  const bannerBadge = useMemo(() => {
    if (!context) {
      return { label: 'Grounded local synthesis', variant: 'neutral' as StatusVariant };
    }
    return providerModeBadge(
      context.provider.mode,
      allowExternalProvider,
      context.provider.external_sharing_allowed,
    );
  }, [context, allowExternalProvider]);

  function clearContext() {
    setJobId('');
    setCameraId('');
    setSessionId('');
    setScenarioId('');
  }

  function handleSuggestionClick(suggestion: string) {
    setQuestion(suggestion.slice(0, MAX_QUESTION_LENGTH));
    setStatusNotice('');
    textareaRef.current?.focus();
  }

  async function submitQuestion() {
    const trimmed = question.trim();
    if (!trimmed || submitting || resetting) return;

    queryControllerRef.current?.abort();
    const controller = new AbortController();
    queryControllerRef.current = controller;

    setSubmitting(true);
    setQueryError('');
    setStatusNotice('');

    const externalOptIn = Boolean(
      context?.provider.external_sharing_allowed && allowExternalProvider,
    );

    const payload: AssistantQueryRequest = {
      question: trimmed,
      conversation_id: conversationId,
      job_id: jobId || null,
      camera_id: cameraId || null,
      session_id: sessionId || null,
      scenario_id: scenarioId || null,
      allow_external_provider: externalOptIn,
    };

    try {
      const response = await queryAssistant(payload, controller.signal);
      if (controller.signal.aborted || queryControllerRef.current !== controller) {
        return;
      }

      const nextTurn: AssistantConversationTurn = {
        turn_id: response.turn_id,
        created_at: response.created_at,
        question: trimmed,
        context: {
          job_id: payload.job_id,
          camera_id: payload.camera_id,
          session_id: payload.session_id,
          scenario_id: payload.scenario_id,
          allow_external_provider: payload.allow_external_provider,
        },
        response,
      };

      setConversationId(response.conversation_id);
      setTurns((prev) => [...prev, nextTurn]);
      setQuestion('');
    } catch (error: unknown) {
      if (controller.signal.aborted || isAbortError(error) || queryControllerRef.current !== controller) {
        return;
      }
      setQueryError(
        errorMessage(error, 'Unable to complete the assistant query. Please verify your context and try again.'),
      );
    } finally {
      if (queryControllerRef.current === controller) {
        queryControllerRef.current = null;
        setSubmitting(false);
      }
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitQuestion();
  }

  function handleComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault();
      void submitQuestion();
    }
  }

  function handleCancel() {
    const controller = queryControllerRef.current;
    if (!controller) return;
    queryControllerRef.current = null;
    controller.abort();
    setSubmitting(false);
    setStatusNotice('Request cancelled.');
  }

  async function handleReset() {
    if (resetting) return;

    if (queryControllerRef.current) {
      queryControllerRef.current.abort();
      queryControllerRef.current = null;
      setSubmitting(false);
    }

    setQueryError('');
    setStatusNotice('');

    if (!conversationId) {
      setTurns([]);
      setQuestion('');
      setStatusNotice('Conversation cleared.');
      return;
    }

    resetControllerRef.current?.abort();
    const controller = new AbortController();
    resetControllerRef.current = controller;
    setResetting(true);

    try {
      await resetAssistantConversation(conversationId, controller.signal);
      if (controller.signal.aborted || resetControllerRef.current !== controller) {
        return;
      }
      setConversationId(null);
      setTurns([]);
      setQuestion('');
      setStatusNotice('Conversation reset.');
    } catch (error: unknown) {
      if (controller.signal.aborted || isAbortError(error) || resetControllerRef.current !== controller) {
        return;
      }
      setQueryError(errorMessage(error, 'Unable to reset conversation.'));
    } finally {
      if (resetControllerRef.current === controller) {
        resetControllerRef.current = null;
        setResetting(false);
      }
    }
  }

  const jobs = context?.available_contexts.jobs ?? [];
  const cameras = context?.available_contexts.cameras ?? [];
  const recordings = context?.available_contexts.recordings ?? [];
  const scenarios = context?.available_contexts.scenarios ?? [];
  const suggestedQuestions = context?.suggested_questions ?? [];

  return (
    <div className="assistant-workspace">
      <section className="panel assistant-banner" aria-label="Provider and evidence honesty disclosure">
        <div className="assistant-banner-top">
          <div>
            <div className="assistant-banner-title">
              <h2>Evidence-grounded AI assistant</h2>
              <StatusBadge status={bannerBadge.label} variant={bannerBadge.variant} />
            </div>
            {context && (
              <p className="assistant-provider-meta">
                Provider: <strong>{context.provider.provider}</strong>
                {context.provider.model ? ` · Model: ${context.provider.model}` : ''}
                {context.provider.configured ? ' · Configured' : ' · Not configured'}
              </p>
            )}
          </div>
          {conversationId && (
            <span className="assistant-context-pill" title="Active conversation identifier">
              Session {conversationId.slice(0, 8)}
            </span>
          )}
        </div>

        {contextLoading ? (
          <p className="assistant-disclosure-copy" role="status" aria-busy="true">
            Loading assistant provider configuration and authorized workspace contexts…
          </p>
        ) : contextError ? (
          <div className="callout callout-critical" role="alert">
            <strong>Assistant context unavailable</strong>
            <span>{contextError}</span>
            <div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setContextRefreshTick((tick) => tick + 1)}
              >
                Retry loading context
              </button>
            </div>
          </div>
        ) : context ? (
          <>
            <p className="assistant-disclosure-copy">{context.provider.disclosure}</p>

            {context.provider.mode === 'unavailable_provider' && (
              <div className="callout callout-warning" role="status">
                <strong>External provider unavailable</strong>
                <span>
                  The configured LLM provider is currently unreachable or misconfigured; responses fall back to
                  evidence-grounded local synthesis or surface explicit error details.
                </span>
              </div>
            )}

            {context.provider.external_sharing_allowed ? (
              <label className="assistant-opt-in">
                <input
                  type="checkbox"
                  checked={allowExternalProvider}
                  disabled={submitting || resetting}
                  onChange={(event) => setAllowExternalProvider(event.target.checked)}
                />
                <span>
                  Allow scoped external LLM formatting (no credentials or raw media shared)
                </span>
              </label>
            ) : (
              <div className="assistant-local-only-note">
                No real external LLM is configured or enabled for external sharing; all answers stay strictly in
                grounded local synthesis mode.
              </div>
            )}

            {context.disclosures.length > 0 && (
              <ul className="assistant-disclosures-list">
                {context.disclosures.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            )}
          </>
        ) : null}
      </section>

      <div className="assistant-layout">
        <aside className="panel assistant-sidebar-panel" aria-label="Authorized context selection">
          <div className="panel-heading">
            <div>
              <h2>Authorized context</h2>
              <p>Scope questions to evidence you are authorized to inspect.</p>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={clearContext}
              disabled={!hasSelectedContext || submitting || resetting}
            >
              Clear context
            </button>
          </div>

          <div className="assistant-context-fields">
            <div className="assistant-field">
              <label htmlFor="assistant-context-job">Upload job</label>
              <select
                id="assistant-context-job"
                value={jobId}
                disabled={contextLoading || submitting || resetting}
                onChange={(event) => setJobId(event.target.value)}
              >
                <option value="">None selected</option>
                {jobs.map((job) => (
                  <option key={job.id} value={job.id}>
                    {job.label} ({job.status}
                    {job.counting_mode ? ` · ${job.counting_mode}` : ''})
                  </option>
                ))}
              </select>
            </div>

            <div className="assistant-field">
              <label htmlFor="assistant-context-camera">Camera</label>
              <select
                id="assistant-context-camera"
                value={cameraId}
                disabled={contextLoading || submitting || resetting}
                onChange={(event) => setCameraId(event.target.value)}
              >
                <option value="">None selected</option>
                {cameras.map((cam) => (
                  <option key={cam.id} value={cam.id}>
                    {cam.label} ({cam.state} · {cam.source_kind})
                  </option>
                ))}
              </select>
            </div>

            <div className="assistant-field">
              <label htmlFor="assistant-context-recording">Recording / session</label>
              <select
                id="assistant-context-recording"
                value={sessionId}
                disabled={contextLoading || submitting || resetting}
                onChange={(event) => setSessionId(event.target.value)}
              >
                <option value="">None selected</option>
                {recordings.map((rec) => (
                  <option key={rec.id} value={rec.id}>
                    {rec.label} ({rec.media_state}
                    {rec.camera_id ? ` · ${rec.camera_id}` : ''})
                  </option>
                ))}
              </select>
            </div>

            <div className="assistant-field">
              <div className="assistant-field-label-row">
                <label htmlFor="assistant-context-scenario">Synthetic scenario</label>
                <span className="epistemic-badge epistemic-synthetic">
                  Synthetic only — separate from operational data
                </span>
              </div>
              <select
                id="assistant-context-scenario"
                value={scenarioId}
                disabled={contextLoading || submitting || resetting}
                onChange={(event) => setScenarioId(event.target.value)}
              >
                <option value="">None selected</option>
                {scenarios.map((scenario) => (
                  <option key={scenario.id} value={scenario.id}>
                    {scenario.label} (rev {scenario.revision})
                  </option>
                ))}
              </select>
            </div>
          </div>

          {scenarioId && (
            <p className="callout callout-info assistant-synthetic-note">
              Synthetic scenario outputs are simulation artifacts and must not be conflated with measured operational
              camera or upload evidence.
            </p>
          )}
        </aside>

        <div className="assistant-main-column">
          {suggestedQuestions.length > 0 && (
            <section className="panel" aria-label="Suggested questions">
              <div className="panel-heading">
                <div>
                  <h2>Suggested questions</h2>
                  <p>Select a prompt to populate the composer.</p>
                </div>
              </div>
              <div className="assistant-suggestions">
                {suggestedQuestions.map((suggestion) => (
                  <button
                    key={suggestion}
                    type="button"
                    className="assistant-chip"
                    disabled={submitting || resetting}
                    onClick={() => handleSuggestionClick(suggestion)}
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            </section>
          )}

          <section className="panel" aria-label="Conversation thread">
            <div className="panel-heading">
              <div>
                <h2>Evidence-grounded thread</h2>
                <p>
                  Every claim is tagged by epistemic provenance and linked to verifiable workspace records.
                </p>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void handleReset()}
                disabled={resetting || (turns.length === 0 && !conversationId && !question.trim())}
              >
                {resetting ? 'Resetting…' : 'Reset conversation'}
              </button>
            </div>

            {statusNotice && (
              <p className="callout callout-info" role="status" style={{ marginBottom: '12px' }}>
                {statusNotice}
              </p>
            )}

            {queryError && (
              <div className="callout callout-critical" role="alert" style={{ marginBottom: '12px' }}>
                <strong>Assistant request failed</strong>
                <span>{queryError}</span>
              </div>
            )}

            <div className="assistant-thread">
              {turns.length === 0 && !submitting ? (
                <div className="assistant-empty">
                  <h3>No questions asked yet</h3>
                  <p>
                    Choose an authorized upload job, camera, recording, or synthetic scenario, or ask a general
                    operational question below.
                  </p>
                </div>
              ) : (
                turns.map((turn) => {
                  const res = turn.response;
                  const evBadge = evidenceBadge(res.evidence_status);
                  const usedBadge = providerModeBadge(
                    res.provider_used.mode,
                    res.provider_used.external_data_shared,
                    res.provider_used.mode === 'external_llm',
                  );
                  const deliveryDisplay = providerDeliveryDisplay(res.provider_used);
                  const contextPills = summarizeTurnContext(turn.context);

                  return (
                    <article key={turn.turn_id} className="assistant-turn" aria-label={`Turn ${turn.turn_id}`}>
                      <div className="assistant-question-block">
                        <div className="assistant-question-meta">
                          <span>Operator question</span>
                          {turn.created_at ? <span>{formatTimestamp(turn.created_at)}</span> : null}
                        </div>
                        <p className="assistant-question-text">{turn.question}</p>
                        {contextPills.length > 0 && (
                          <div className="assistant-context-pills">
                            {contextPills.map((pill) => (
                              <span key={pill} className="assistant-context-pill">
                                {pill}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>

                      <div className="assistant-response-block">
                        <div className="assistant-response-header">
                          <div className="assistant-response-badges">
                            <StatusBadge status={evBadge.label} variant={evBadge.variant} />
                            <StatusBadge status={usedBadge.label} variant={usedBadge.variant} />
                            <StatusBadge status={deliveryDisplay.label} variant={deliveryDisplay.variant} />
                          </div>
                          <span className="assistant-provider-meta">
                            {res.provider_used.provider}
                            {res.provider_used.model ? ` · ${res.provider_used.model}` : ''}
                            {` · ${deliveryDisplay.sharingText}`}
                          </span>
                        </div>

                        <p className="assistant-summary">{res.answer_summary}</p>

                        {res.sections.length > 0 && (
                          <div className="assistant-sections">
                            {res.sections.map((section, idx) => {
                              const tagMeta = epistemicDisplay(section.epistemic_tag);
                              return (
                                <section key={`${turn.turn_id}-sec-${idx}`} className="assistant-section-card">
                                  <div className="assistant-section-head">
                                    <h4>{section.heading}</h4>
                                    <span className={tagMeta.className}>{tagMeta.label}</span>
                                  </div>
                                  {section.content && (
                                    <p className="assistant-section-content">{section.content}</p>
                                  )}
                                  {section.bullets.length > 0 && (
                                    <ul className="assistant-section-bullets">
                                      {section.bullets.map((bullet, bulletIdx) => (
                                        <li key={bulletIdx}>{bullet}</li>
                                      ))}
                                    </ul>
                                  )}
                                </section>
                              );
                            })}
                          </div>
                        )}

                        {res.citations.length > 0 && (
                          <div className="assistant-citations">
                            <h4 className="assistant-citations-title">Evidence References</h4>
                            <ul className="assistant-citation-list" style={{ listStyle: 'none', margin: 0, padding: 0 }}>
                              {res.citations.map((citation, citeIdx) => (
                                <CitationCard
                                  key={`${turn.turn_id}-cite-${citation.source_id}-${citeIdx}`}
                                  citation={citation}
                                />
                              ))}
                            </ul>
                          </div>
                        )}

                        {(res.warnings.length > 0 || res.limitations.length > 0) && (
                          <div className="assistant-callouts-grid">
                            {res.warnings.length > 0 && (
                              <div className="callout callout-warning" role="status">
                                <strong>Warnings</strong>
                                <ul className="assistant-callout-list">
                                  {res.warnings.map((warning, wIdx) => (
                                    <li key={wIdx}>{warning}</li>
                                  ))}
                                </ul>
                              </div>
                            )}

                            {res.limitations.length > 0 && (
                              <div className="callout callout-info">
                                <strong>Limitations</strong>
                                <ul className="assistant-callout-list">
                                  {res.limitations.map((limitation, lIdx) => (
                                    <li key={lIdx}>{limitation}</li>
                                  ))}
                                </ul>
                              </div>
                            )}
                          </div>
                        )}

                        {(res.provider_used.disclosure || deliveryDisplay.footerNotice) && (
                          <p className="assistant-provider-footer">
                            Delivery: {deliveryDisplay.label}
                            {res.provider_used.disclosure ? ` · ${res.provider_used.disclosure}` : ''}
                            {deliveryDisplay.footerNotice ? ` · ${deliveryDisplay.footerNotice}` : ''}
                          </p>
                        )}
                      </div>
                    </article>
                  );
                })
              )}

              {submitting && (
                <div className="callout callout-info" role="status" aria-busy="true">
                  Gathering authorized CrowdDNA evidence and synthesizing structured response…
                </div>
              )}
            </div>
          </section>

          <section className="panel" aria-label="Question composer">
            <form className="assistant-composer-form" onSubmit={handleSubmit}>
              <div className="assistant-composer-label">
                <label htmlFor="assistant-question-input">Ask a question</label>
                <span className="assistant-char-counter" aria-live="polite">
                  {question.length} / {MAX_QUESTION_LENGTH}
                </span>
              </div>

              <textarea
                ref={textareaRef}
                id="assistant-question-input"
                className="assistant-textarea"
                value={question}
                maxLength={MAX_QUESTION_LENGTH}
                disabled={submitting || resetting}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={handleComposerKeyDown}
                placeholder="Ask about measured counts, queue congestion, camera health, incident history, or synthetic scenario results…"
              />

              <div className="assistant-composer-actions">
                <div className="assistant-composer-primary-actions">
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={!question.trim() || submitting || resetting || contextLoading}
                  >
                    {submitting ? 'Querying…' : 'Ask assistant'}
                  </button>

                  {submitting && (
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={handleCancel}
                    >
                      Cancel
                    </button>
                  )}
                </div>

                <span className="assistant-provider-meta">
                  Ctrl+Enter to submit · Raw video frames and credentials are never sent externally
                </span>
              </div>
            </form>
          </section>
        </div>
      </div>
    </div>
  );
}

export default AssistantWorkspace;
