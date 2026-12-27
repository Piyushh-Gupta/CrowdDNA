import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../../api/client';
import { AuthProvider, type Account } from '../../providers/AuthProvider';
import { ThemeProvider } from '../../providers/ThemeProvider';
import { ProductShell } from '../product/Product';
import { AssistantWorkspace } from './AssistantWorkspace';
import type { AssistantContextResponse, AssistantQueryResponse } from './types';

function makeAccount(): Account {
  return {
    username: 'operator-a',
    role: 'operator',
    expires_at: Math.floor(Date.now() / 1000) + 3600,
    csrf: 'csrf-token-test',
  };
}

function makeContext(overrides: Partial<AssistantContextResponse> = {}): AssistantContextResponse {
  return {
    provider: {
      provider: 'disabled',
      configured: false,
      model: null,
      mode: 'grounded_deterministic',
      external_sharing_allowed: false,
      disclosure: 'Grounded local synthesis only. No external LLM provider is active.',
    },
    available_contexts: {
      jobs: [
        {
          id: 'job-1',
          label: 'Concourse Morning Clip',
          status: 'completed',
          counting_mode: 'density_assisted',
        },
      ],
      cameras: [
        {
          id: 'cam-north',
          label: 'North Gate RTSP',
          state: 'streaming',
          source_kind: 'rtsp',
        },
      ],
      recordings: [
        {
          id: 'rec-99',
          label: 'Session 99 Recording',
          camera_id: 'cam-north',
          media_state: 'ready',
        },
      ],
      scenarios: [
        {
          id: 'scen-evac',
          label: 'Hall Evacuation Baseline',
          revision: 3,
        },
      ],
    },
    suggested_questions: [
      'Summarize measured peak occupancy and experimental queue metrics for the selected job.',
      'Are there any camera health warnings right now?',
    ],
    disclosures: [
      'Image-space counts require surveyed calibration for physical density.',
      'Synthetic scenarios are strictly separate from operational telemetry.',
    ],
    ...overrides,
  };
}

function makeQueryResponse(overrides: Partial<AssistantQueryResponse> = {}): AssistantQueryResponse {
  return {
    conversation_id: 'conv-abc-1234',
    turn_id: 'turn-1',
    created_at: 1_760_000_500,
    answer_summary: 'Peak count reached 142 tracked people; queue crossing rate is experimental and synthetic evacuation baseline peaked at 180.',
    sections: [
      {
        heading: 'Observed upload counts',
        epistemic_tag: 'measured',
        content: 'Completed analysis recorded a peak count of 142 people in image space.',
        bullets: ['Peak frame occurred at 12.5s', 'Counting mode: density_assisted'],
      },
      {
        heading: 'Queue line crossings',
        epistemic_tag: 'experimental',
        content: 'Directional line-crossing flow rate is experimental and requires operator visual check.',
        bullets: ['14 crossings/min during peak interval'],
      },
      {
        heading: 'Synthetic scenario comparison',
        epistemic_tag: 'synthetic',
        content: 'Simulation scenario rev 3 estimated 180 agents under assumed parameters.',
        bullets: ['Not operational measurement'],
      },
    ],
    citations: [
      {
        source_kind: 'job',
        source_id: 'job-1',
        label: 'Concourse Morning Clip',
        epistemic_tag: 'measured',
        timestamp_s: 12.5,
        occurred_at: null,
        workspace_path: '/monitoring?job_id=job-1',
        excerpt: 'Peak count 142 at 12.5s in uploaded clip.',
      },
      {
        source_kind: 'simulation',
        source_id: 'scen-evac',
        label: 'Hall Evacuation Baseline',
        epistemic_tag: 'synthetic',
        timestamp_s: null,
        occurred_at: null,
        workspace_path: '/simulation?scenario_id=scen-evac',
        excerpt: 'Synthetic PySocialForce baseline run.',
      },
      {
        source_kind: 'system_health',
        source_id: 'unsafe-ref',
        label: 'Blocked External Ref',
        epistemic_tag: 'limitation',
        timestamp_s: null,
        occurred_at: null,
        workspace_path: '//evil.example.com/phish',
        excerpt: 'Non-internal path must not render as an anchor link.',
      },
    ],
    evidence_status: 'grounded',
    provider_used: {
      provider: 'disabled',
      mode: 'grounded_deterministic',
      model: null,
      external_data_shared: false,
      delivery_status: 'not_attempted',
      disclosure: 'Synthesized locally from authorized CrowdDNA evidence.',
    },
    limitations: ['Line-crossing metrics are experimental image-space heuristics.'],
    warnings: [],
    ...overrides,
  };
}

function renderAssistant(initialEntries: string[] = ['/assistant']) {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <MemoryRouter initialEntries={initialEntries}>
          <AssistantWorkspace />
        </MemoryRouter>
      </AuthProvider>
    </ThemeProvider>,
  );
}

describe('M9.17 Evidence-Grounded AI Assistant Workspace', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders provider disclosure, suggested questions, submits scoped query, and displays epistemic badges & safe deep-links', async () => {
    const context = makeContext();
    const queryRes = makeQueryResponse();

    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount() as never;
      if (url === '/api/assistant/context') return context as never;
      return {} as never;
    });

    const postSpy = vi.spyOn(apiClient, 'post').mockResolvedValue(queryRes as never);

    renderAssistant();

    expect(
      await screen.findByText('Grounded local synthesis only. No external LLM provider is active.'),
    ).toBeInTheDocument();
    expect(screen.getByText('Grounded local synthesis')).toBeInTheDocument();
    expect(screen.getByText('Synthetic only — separate from operational data')).toBeInTheDocument();
    expect(
      screen.getByText(/No real external LLM is configured or enabled/i),
    ).toBeInTheDocument();

    const suggestionChip = screen.getByRole('button', {
      name: 'Summarize measured peak occupancy and experimental queue metrics for the selected job.',
    });
    fireEvent.click(suggestionChip);

    const textarea = screen.getByLabelText('Ask a question') as HTMLTextAreaElement;
    expect(textarea.value).toBe(
      'Summarize measured peak occupancy and experimental queue metrics for the selected job.',
    );

    fireEvent.change(screen.getByLabelText('Upload job'), { target: { value: 'job-1' } });
    fireEvent.change(screen.getByLabelText('Synthetic scenario'), { target: { value: 'scen-evac' } });

    fireEvent.click(screen.getByRole('button', { name: 'Ask assistant' }));

    await waitFor(() => {
      expect(postSpy).toHaveBeenCalledTimes(1);
    });

    expect(postSpy.mock.calls[0][0]).toBe('/api/assistant/query');
    expect(postSpy.mock.calls[0][1]).toEqual({
      question: 'Summarize measured peak occupancy and experimental queue metrics for the selected job.',
      conversation_id: null,
      job_id: 'job-1',
      camera_id: null,
      session_id: null,
      scenario_id: 'scen-evac',
      allow_external_provider: false,
    });

    const thread = screen.getByLabelText('Conversation thread');
    expect(await within(thread).findByText(queryRes.answer_summary)).toBeInTheDocument();
    expect(within(thread).getByText('Grounded')).toBeInTheDocument();
    expect(within(thread).getAllByText('Measured').length).toBeGreaterThanOrEqual(1);
    expect(within(thread).getByText('Experimental')).toBeInTheDocument();
    expect(within(thread).getAllByText('Synthetic').length).toBeGreaterThanOrEqual(1);
    expect(within(thread).getByText('Limitations')).toBeInTheDocument();

    const jobLink = within(thread).getByRole('link', { name: 'Concourse Morning Clip' });
    expect(jobLink).toHaveAttribute('href', '/monitoring?job_id=job-1');

    const simLink = within(thread).getByRole('link', { name: 'Hall Evacuation Baseline' });
    expect(simLink).toHaveAttribute('href', '/simulation?scenario_id=scen-evac');

    // Guarded non-internal path must not render as a clickable link
    expect(within(thread).queryByRole('link', { name: 'Blocked External Ref' })).not.toBeInTheDocument();
    expect(within(thread).getByText('Blocked External Ref')).toBeInTheDocument();
  });

  it('keeps external LLM opt-in unchecked by default and passes allow_external_provider only when checked', async () => {
    const context = makeContext({
      provider: {
        provider: 'openai_compatible',
        configured: true,
        model: 'gpt-4o-mini',
        mode: 'external_llm',
        external_sharing_allowed: true,
        disclosure: 'External LLM formatting is available only when explicitly enabled per query.',
      },
    });

    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount() as never;
      if (url === '/api/assistant/context') return context as never;
      return {} as never;
    });

    const postSpy = vi.spyOn(apiClient, 'post').mockResolvedValue(
      makeQueryResponse({
        provider_used: {
          provider: 'openai_compatible',
          mode: 'external_llm',
          model: 'gpt-4o-mini',
          external_data_shared: true,
          disclosure: 'Formatted via scoped external LLM without media or credentials.',
        },
      }) as never,
    );

    renderAssistant();

    const optInCheckbox = (await screen.findByLabelText(
      'Allow scoped external LLM formatting (no credentials or raw media shared)',
    )) as HTMLInputElement;
    expect(optInCheckbox.checked).toBe(false);

    fireEvent.click(optInCheckbox);
    expect(optInCheckbox.checked).toBe(true);
    expect(screen.getByText('External LLM opt-in')).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Ask a question'), {
      target: { value: 'Check queue status' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Ask assistant' }));

    await waitFor(() => expect(postSpy).toHaveBeenCalledTimes(1));
    expect(postSpy.mock.calls[0][1]).toMatchObject({
      allow_external_provider: true,
    });
  });

  it('cancels an in-flight request cleanly via AbortController without stale state overwrites and resets conversation via DELETE', async () => {
    const context = makeContext();
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount() as never;
      if (url === '/api/assistant/context') return context as never;
      return {} as never;
    });

    let capturedSignal: AbortSignal | undefined;
    let resolvePending!: (val: AssistantQueryResponse) => void;
    const pendingPromise = new Promise<AssistantQueryResponse>((resolve) => {
      resolvePending = resolve;
    });

    const postSpy = vi
      .spyOn(apiClient, 'post')
      .mockImplementation((_url: string, _data: unknown, _key?: string, signal?: AbortSignal) => {
        capturedSignal = signal;
        return pendingPromise as never;
      });

    const deleteSpy = vi.spyOn(apiClient, 'delete').mockResolvedValue(undefined as never);

    renderAssistant();
    await screen.findByText(context.provider.disclosure);

    // 1. Trigger in-flight query and cancel it
    fireEvent.change(screen.getByLabelText('Ask a question'), {
      target: { value: 'Slow query that will be aborted' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Ask assistant' }));

    const cancelBtn = await screen.findByRole('button', { name: 'Cancel' });
    expect(capturedSignal?.aborted).toBe(false);

    fireEvent.click(cancelBtn);

    expect(capturedSignal?.aborted).toBe(true);
    expect(screen.getByText('Request cancelled.')).toBeInTheDocument();

    // Even if the cancelled request later resolves, it must not overwrite the thread
    resolvePending(makeQueryResponse({ answer_summary: 'STALE_CANCELLED_RESPONSE' }));
    await waitFor(() => {
      expect(screen.queryByText('STALE_CANCELLED_RESPONSE')).not.toBeInTheDocument();
    });

    // 2. Submit a completed query then reset the conversation
    const completedResponse = makeQueryResponse({
      conversation_id: 'conv-reset-99',
      answer_summary: 'Completed grounded summary before reset.',
    });
    postSpy.mockResolvedValueOnce(completedResponse as never);

    fireEvent.change(screen.getByLabelText('Ask a question'), {
      target: { value: 'Follow-up query' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Ask assistant' }));

    expect(
      await screen.findByText('Completed grounded summary before reset.'),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Reset conversation' }));

    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith(
        '/api/assistant/conversations/conv-reset-99',
        expect.any(AbortSignal),
      );
    });

    expect(await screen.findByText('Conversation reset.')).toBeInTheDocument();
    expect(screen.queryByText('Completed grounded summary before reset.')).not.toBeInTheDocument();
    expect(screen.getByText('No questions asked yet')).toBeInTheDocument();
  });

  it('surfaces unavailable provider warnings and request errors cleanly', async () => {
    const context = makeContext({
      provider: {
        provider: 'ollama',
        configured: true,
        model: 'llama3.1',
        mode: 'unavailable_provider',
        external_sharing_allowed: false,
        disclosure: 'Configured Ollama provider is unreachable; fallback mode active.',
      },
    });

    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount() as never;
      if (url === '/api/assistant/context') return context as never;
      return {} as never;
    });

    const postSpy = vi
      .spyOn(apiClient, 'post')
      .mockRejectedValueOnce(new Error('Provider connection refused'))
      .mockResolvedValueOnce(
        makeQueryResponse({
          evidence_status: 'insufficient_evidence',
          provider_used: {
            provider: 'ollama',
            mode: 'provider_error',
            model: 'llama3.1',
            external_data_shared: false,
            disclosure: 'External provider failed; local deterministic fallback used.',
          },
          warnings: ['Ollama service timed out; response fell back to deterministic summary.'],
        }) as never,
      );

    renderAssistant();

    expect(await screen.findByText('Provider fallback/error')).toBeInTheDocument();
    expect(screen.getByText('External provider unavailable')).toBeInTheDocument();

    // First query fails -> error alert
    fireEvent.change(screen.getByLabelText('Ask a question'), {
      target: { value: 'Trigger error' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Ask assistant' }));

    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Provider connection refused');

    // Second query returns provider_error + warnings
    fireEvent.click(screen.getByRole('button', { name: 'Ask assistant' }));
    await waitFor(() => expect(postSpy).toHaveBeenCalledTimes(2));

    expect(await screen.findByText('Insufficient evidence')).toBeInTheDocument();
    expect(
      screen.getByText('Ollama service timed out; response fell back to deterministic summary.'),
    ).toBeInTheDocument();
  });

  it('integrates with ProductShell sidebar and /assistant heading', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount() as never;
      if (url === '/api/assistant/context') return makeContext() as never;
      return {} as never;
    });

    render(
      <ThemeProvider>
        <AuthProvider>
          <MemoryRouter initialEntries={['/assistant']}>
            <ProductShell>
              <Routes>
                <Route path="/assistant" element={<AssistantWorkspace />} />
              </Routes>
            </ProductShell>
          </MemoryRouter>
        </AuthProvider>
      </ThemeProvider>,
    );

    expect(await screen.findByRole('heading', { name: 'AI Assistant', level: 1 })).toBeInTheDocument();
    const navLink = screen.getByRole('link', { name: 'AI Assistant' });
    expect(navLink).toHaveAttribute('href', '/assistant');
  });

  it('surfaces delivery_status accurately and never labels attempted or unknown external transmissions as Local only', async () => {
    const context = makeContext({
      provider: {
        provider: 'openai_compatible',
        configured: true,
        model: 'gpt-4o-mini',
        mode: 'external_llm',
        external_sharing_allowed: true,
        disclosure: 'External LLM formatting is available only when explicitly enabled per query.',
      },
    });

    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount() as never;
      if (url === '/api/assistant/context') return context as never;
      return {} as never;
    });

    vi.spyOn(apiClient, 'post')
      .mockResolvedValueOnce(
        makeQueryResponse({
          turn_id: 'turn-confirmed',
          answer_summary: 'Confirmed external synthesis turn.',
          provider_used: {
            provider: 'openai_compatible',
            mode: 'external_llm',
            model: 'gpt-4o-mini',
            external_data_shared: true,
            delivery_status: 'transmission_confirmed',
            disclosure: 'Formatted via opt-in external provider.',
          },
        }) as never,
      )
      .mockResolvedValueOnce(
        makeQueryResponse({
          turn_id: 'turn-attempted',
          answer_summary: 'Attempted external transmission fallback turn.',
          provider_used: {
            provider: 'openai_compatible',
            mode: 'provider_error',
            model: 'gpt-4o-mini',
            external_data_shared: false,
            delivery_status: 'transmission_attempted',
            disclosure: 'Provider timed out; deterministic fallback used.',
          },
        }) as never,
      )
      .mockResolvedValueOnce(
        makeQueryResponse({
          turn_id: 'turn-unknown',
          answer_summary: 'Unknown external delivery fallback turn.',
          provider_used: {
            provider: 'openai_compatible',
            mode: 'provider_error',
            model: 'gpt-4o-mini',
            external_data_shared: false,
            delivery_status: 'unknown_delivery',
            disclosure: 'Provider response could not be verified.',
          },
        }) as never,
      )
      .mockResolvedValueOnce(
        makeQueryResponse({
          turn_id: 'turn-not-attempted',
          answer_summary: 'Pre-flight blocked local-only fallback turn.',
          provider_used: {
            provider: 'openai_compatible',
            mode: 'provider_error',
            model: 'gpt-4o-mini',
            external_data_shared: false,
            delivery_status: 'not_attempted',
            disclosure: 'Blocked before outbound request; stayed local.',
          },
        }) as never,
      );

    renderAssistant();
    await screen.findByText(context.provider.disclosure);

    for (const q of ['Query 1', 'Query 2', 'Query 3', 'Query 4']) {
      fireEvent.change(screen.getByLabelText('Ask a question'), { target: { value: q } });
      fireEvent.click(screen.getByRole('button', { name: 'Ask assistant' }));
      await waitFor(() => expect(screen.getByLabelText('Ask a question')).toHaveValue(''));
    }

    const confirmedTurn = screen.getByLabelText('Turn turn-confirmed');
    expect(within(confirmedTurn).getByText('Transmission confirmed')).toBeInTheDocument();
    expect(within(confirmedTurn).queryByText(/Local only/i)).not.toBeInTheDocument();

    const attemptedTurn = screen.getByLabelText('Turn turn-attempted');
    expect(within(attemptedTurn).getByText('Transmission attempted')).toBeInTheDocument();
    expect(within(attemptedTurn).getByText(/attempted before fallback/i)).toBeInTheDocument();
    expect(within(attemptedTurn).queryByText(/Local only/i)).not.toBeInTheDocument();

    const unknownTurn = screen.getByLabelText('Turn turn-unknown');
    expect(within(unknownTurn).getByText('Unknown delivery')).toBeInTheDocument();
    expect(within(unknownTurn).getByText(/delivery status is unknown/i)).toBeInTheDocument();
    expect(within(unknownTurn).queryByText(/Local only/i)).not.toBeInTheDocument();

    const notAttemptedTurn = screen.getByLabelText('Turn turn-not-attempted');
    expect(within(notAttemptedTurn).getByText('Not attempted')).toBeInTheDocument();
    expect(within(notAttemptedTurn).getByText(/Local only/i)).toBeInTheDocument();
  });
});
