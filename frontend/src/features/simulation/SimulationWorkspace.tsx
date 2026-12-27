import { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useAuth, type Account } from '../../providers/AuthProvider';
import {
  cancelSimulation, removeScenario, removeSimulation, saveScenario, simulationExportUrl, simulationRun,
  simulationRuns, simulationScenarios, startSimulation, startSweep,
  type Scenario, type ScenarioDraft, type SimulationRun, type SweepParameter,
} from './api';
import { ScenarioEditor } from './ScenarioEditor';
import { RunComparison, SimulationResultView, SimulationStatus } from './SimulationResultView';
import { newScenario, parameterFields, sweepFields } from './simulationFields';
import './simulation.css';

type Edit = { initial: ScenarioDraft; prior?: Scenario };
const active = (run: SimulationRun) => run.status === 'queued' || run.status === 'running';
const errorText = (error: unknown) => error instanceof Error ? error.message : 'The simulation request could not be completed.';

function sweepLabel(run: SimulationRun) {
  return run.sweep ? `${parameterFields[run.sweep.parameter].label} = ${run.sweep.value}` : '—';
}

function runLabel(run: SimulationRun) {
  const label = `${run.scenario_name} · rev ${run.scenario_revision} · ${new Date(run.created_at * 1000).toLocaleString()}`;
  return run.sweep ? `${label} · ${sweepLabel(run)}` : label;
}

function asDraft(scenario: Scenario): ScenarioDraft {
  return { name: scenario.name, config: scenario.config, layout_ref: scenario.layout_ref };
}

function useRunDetail(key: readonly unknown[], id: string) {
  return useQuery({ queryKey: [...key, 'run', id], enabled: Boolean(id),
    queryFn: ({ signal }) => simulationRun(id, signal),
    staleTime: query => query.state.data && !active(query.state.data) ? 300_000 : 0,
    refetchInterval: query => query.state.data && active(query.state.data) ? 1200 : false });
}

function SweepForm({ seed, busy, start }: {
  seed: number; busy: boolean; start: (parameter: SweepParameter, values: number[]) => void;
}) {
  const [parameter, setParameter] = useState<SweepParameter>('arrival_rate_per_s');
  const [input, setInput] = useState('');
  const [error, setError] = useState('');
  const bounds = parameterFields[parameter];
  return <form className="sim-sweep" aria-label="Parameter sweep" onSubmit={event => {
    event.preventDefault();
    const entries = input.split(',').map(value => value.trim());
    const values = entries.map(Number);
    const invalid = entries.some(value => !value) || values.some(value => !Number.isFinite(value) ||
      value < bounds.min || value > bounds.max || (bounds.step === 1 && !Number.isInteger(value)));
    if (invalid || values.length < 2 || values.length > 4 || new Set(values).size !== values.length) {
      setError(`Enter two to four distinct ${bounds.step === 1 ? 'whole numbers' : 'values'} from ${bounds.min} to ${bounds.max}.`);
      return;
    }
    setError('');
    start(parameter, values);
  }}>
    <h3>Parameter sweep</h3>
    <p>Vary one input across two to four runs. Each run uses seed {seed} and the same other inputs.</p>
    <div className="sim-inline">
      <label>Sweep parameter<select disabled={busy} value={parameter} onChange={event => {
        setParameter(event.target.value as SweepParameter); setError('');
      }}>{sweepFields.map(field => <option key={field} value={field}>{parameterFields[field].label}</option>)}</select></label>
      <label>Sweep values<input disabled={busy} required maxLength={80} placeholder="1, 2, 3" value={input}
        onChange={event => setInput(event.target.value)} /></label>
      <button type="submit" className="btn btn-primary btn-sm" disabled={busy}>Start sweep</button>
    </div>
    {error && <p role="alert">{error}</p>}
  </form>;
}

function SimulationContent({ account }: { account: Account }) {
  const canWrite = account.role === 'admin' || account.role === 'operator';
  const client = useQueryClient();
  const key = ['simulation', account.username, account.role, account.expires_at];
  const scenariosKey = [...key, 'scenarios'];
  const runsKey = [...key, 'runs'];
  const [scenarioId, setScenarioId] = useState('');
  const [edit, setEdit] = useState<Edit | null>(null);
  const [showSweep, setShowSweep] = useState(false);
  const [runId, setRunId] = useState('');
  const [compareId, setCompareId] = useState('');
  const [confirm, setConfirm] = useState<'scenario' | 'run' | null>(null);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const scenarioQuery = useQuery({ queryKey: scenariosKey, queryFn: ({ signal }) => simulationScenarios(signal) });
  const runList = useQuery({ queryKey: runsKey, queryFn: ({ signal }) => simulationRuns(signal),
    refetchInterval: query => query.state.data?.items.some(active) ? 1200 : false });
  const runDetail = useRunDetail(key, runId);
  const compareDetail = useRunDetail(key, compareId);
  const scenarios = scenarioQuery.data?.items ?? [];
  const scenario = scenarios.find(item => item.id === scenarioId) ?? scenarios[0];
  const runs = runList.data?.items ?? [];
  const run = runDetail.data;
  const comparison = compareDetail.data;
  const completed = runs.filter(item => item.status === 'completed' && item.id !== runId);
  const sweepId = run?.sweep?.id;
  const sweepPeers = sweepId ? completed.filter(item => item.sweep?.id === sweepId) : [];
  const otherPeers = sweepId ? completed.filter(item => item.sweep?.id !== sweepId) : completed;

  async function perform(task: () => Promise<void>, message: string) {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await task();
      setNotice(message);
    } catch (cause) {
      setError(errorText(cause));
    } finally {
      setBusy(false);
    }
  }

  function openRun(id: string) {
    setRunId(id);
    setCompareId('');
    setConfirm(null);
  }

  function registerRuns(added: SimulationRun[]) {
    for (const item of added) client.setQueryData([...key, 'run', item.id], item);
    if (added[0]) openRun(added[0].id);
    void client.invalidateQueries({ queryKey: runsKey });
  }

  return <div className="simulation-workspace" data-testid="simulation-workspace">
    <section className="panel sim-disclosure" aria-label="Synthetic simulation disclosure">
      <div className="sim-heading"><h2>What-if scenarios</h2><span className="sim-tag">Synthetic</span></div>
      <p>Explore how assumptions affect a modeled crowd. Counts, trajectories and queue measures are synthetic and provide no real-world safety validation.</p>
      {!canWrite && <p>Read-only access to authorized scenarios and runs.</p>}
    </section>
    {error && <p className="sim-feedback" role="alert">{error}</p>}
    {notice && <p className="sim-feedback" role="status">{notice}</p>}

    <section className="panel" aria-label="Simulation scenarios">
      <div className="sim-heading">
        <h2>Scenarios</h2>
        {canWrite && <button className="btn btn-primary btn-sm" type="button" disabled={busy || Boolean(edit)}
          onClick={() => { setEdit({ initial: newScenario() }); setConfirm(null); setShowSweep(false); }}>New scenario</button>}
      </div>
      {scenarioQuery.isError && <p role="alert">{errorText(scenarioQuery.error)} <button className="btn btn-secondary btn-sm"
        type="button" onClick={() => void scenarioQuery.refetch()}>Retry scenarios</button></p>}
      {scenarioQuery.isPending && <p role="status">Loading scenarios…</p>}
      {scenario && <>
        <label>Select scenario<select aria-label="Select scenario" disabled={busy || Boolean(edit)} value={scenario.id}
          onChange={event => { setScenarioId(event.target.value); setConfirm(null); setShowSweep(false); }}>
          {scenarios.map(item => <option key={item.id} value={item.id}>{item.name} · rev {item.revision}</option>)}
        </select></label>
        <p className="sim-meta">Revision {scenario.revision} · Seed {scenario.config.parameters.seed} · {scenario.config.parameters.duration_s} s
          {scenario.layout_ref && ' · Floorplan revision pinned'}</p>
        {canWrite && <div className="sim-inline">
          <button className="btn btn-primary btn-sm" type="button" disabled={busy || Boolean(edit)} onClick={() => {
            void perform(async () => registerRuns([await startSimulation(scenario)]), 'Simulation queued.');
          }}>Run simulation</button>
          <button className="btn btn-secondary btn-sm" type="button" disabled={busy || Boolean(edit)} aria-expanded={showSweep}
            onClick={() => { setShowSweep(!showSweep); setConfirm(null); }}>Parameter sweep</button>
          <button className="btn btn-secondary btn-sm" type="button" disabled={busy || Boolean(edit)} onClick={() => {
            setEdit({ initial: asDraft(scenario), prior: scenario }); setShowSweep(false); setConfirm(null);
          }}>Edit scenario</button>
          <button className="btn btn-secondary btn-sm" type="button" disabled={busy || Boolean(edit)} onClick={() => {
            setEdit({ initial: { ...asDraft(scenario), name: `Copy of ${scenario.name}`.slice(0, 100) } }); setShowSweep(false); setConfirm(null);
          }}>Duplicate scenario</button>
          <button className="btn btn-secondary btn-sm" type="button" disabled={busy || Boolean(edit)} onClick={() => {
            setConfirm('scenario'); setShowSweep(false);
          }}>Delete scenario</button>
        </div>}
        {confirm === 'scenario' && <div className="sim-confirm" role="group" aria-label="Confirm scenario deletion">
          <p>Delete {scenario.name}? Its retained runs keep their original inputs.</p>
          <button className="btn btn-secondary btn-sm" type="button" disabled={busy} onClick={() => setConfirm(null)}>Keep scenario</button>
          <button className="btn btn-secondary btn-sm" type="button" disabled={busy} onClick={() => {
            void perform(async () => {
              await removeScenario(scenario);
              setConfirm(null);
              setScenarioId('');
              await client.invalidateQueries({ queryKey: scenariosKey });
            }, 'Scenario deleted.');
          }}>Confirm scenario deletion</button>
        </div>}
        {showSweep && <SweepForm key={scenario.id} seed={scenario.config.parameters.seed} busy={busy} start={(parameter, values) => {
          void perform(async () => registerRuns((await startSweep(scenario, parameter, values)).items), 'Sweep runs queued.');
        }} />}
      </>}
      {!scenario && !scenarioQuery.isPending && !scenarioQuery.isError && !edit && <p>No saved scenarios.</p>}
      {edit && <ScenarioEditor initial={edit.initial} account={`${account.username}:${account.role}:${account.expires_at}`} busy={busy}
        heading={edit.prior ? 'Edit scenario' : 'Create scenario'}
        footer={<button className="btn btn-secondary" type="button" onClick={() => setEdit(null)}>Cancel editing</button>}
        onSave={draft => void perform(async () => {
          const saved = await saveScenario(draft, edit.prior);
          client.setQueryData<{ items: Scenario[] }>(scenariosKey, data => ({ items: [saved, ...(data?.items ?? []).filter(item => item.id !== saved.id)] }));
          setScenarioId(saved.id);
          setEdit(null);
          void client.invalidateQueries({ queryKey: scenariosKey });
        }, 'Scenario saved.')} />}
    </section>

    <section className="panel" aria-label="Simulation run history">
      <div className="sim-heading"><h2>Run history</h2><button className="btn btn-secondary btn-sm" type="button"
        disabled={runList.isFetching} onClick={() => void runList.refetch()}>Refresh runs</button></div>
      {runList.isError && <p role="alert">{errorText(runList.error)}</p>}
      {runList.isPending && <p role="status">Loading runs…</p>}
      {runs.length === 0 && !runList.isPending && !runList.isError && <p>No simulation runs.</p>}
      {runs.length > 0 && <div className="sim-scroll sim-history" tabIndex={0} role="region" aria-label="Retained simulation runs">
        <table><thead><tr><th>Scenario</th><th>Status</th><th>Seed</th><th>Sweep value</th><th>Created</th><th>Action</th></tr></thead>
          <tbody>{runs.map(item => <tr key={item.id} className={item.id === runId ? 'sim-open-run' : undefined}>
            <th scope="row">{item.scenario_name} <small>rev {item.scenario_revision}</small></th>
            <td><SimulationStatus status={item.status} /></td><td>{item.seed}</td><td>{sweepLabel(item)}</td>
            <td>{new Date(item.created_at * 1000).toLocaleString()}</td>
            <td><button className="btn btn-secondary btn-sm" type="button" aria-pressed={item.id === runId} onClick={() => openRun(item.id)}>Open run</button></td>
          </tr>)}</tbody>
        </table>
      </div>}
    </section>

    {runId && <section className="panel" aria-label="Selected simulation run">
      {runDetail.isError && <p role="alert">{errorText(runDetail.error)} <button className="btn btn-secondary btn-sm" type="button"
        onClick={() => void runDetail.refetch()}>Retry run</button></p>}
      {!run && runDetail.isPending && <p role="status">Loading selected run…</p>}
      {run && <>
        <div className="sim-heading"><h2>{run.scenario_name}</h2><SimulationStatus status={run.status} /></div>
        <p className="sim-meta">Saved revision {run.scenario_revision} · Seed {run.seed} · {run.config.parameters.duration_s} s
          {run.layout_ref && ' · Floorplan revision pinned'}{run.sweep && ` · ${sweepLabel(run)}`}</p>
        <div className="sim-inline">
          {canWrite && active(run) && <button className="btn btn-secondary btn-sm" type="button" disabled={busy} onClick={() => {
            void perform(async () => {
              const cancelled = await cancelSimulation(run.id);
              client.setQueryData([...key, 'run', run.id], cancelled);
              void client.invalidateQueries({ queryKey: runsKey });
            }, 'Cancellation requested.');
          }}>Cancel run</button>}
          {run.status === 'completed' && run.result && <>
            <a className="btn btn-secondary btn-sm" href={simulationExportUrl(run.id, 'json')} download>Export JSON</a>
            <a className="btn btn-secondary btn-sm" href={simulationExportUrl(run.id, 'csv')} download>Export CSV</a>
          </>}
          {canWrite && !active(run) && <button className="btn btn-secondary btn-sm" type="button" disabled={busy}
            onClick={() => setConfirm('run')}>Delete run</button>}
          {run.status === 'completed' && completed.length > 0 && <label>Compare with run<select aria-label="Compare with run" value={compareId}
            onChange={event => setCompareId(event.target.value)}>
            <option value="">Select completed run</option>
            {sweepPeers.length > 0 && <optgroup label="Same parameter sweep">
              {sweepPeers.map(item => <option key={item.id} value={item.id}>{runLabel(item)}</option>)}
            </optgroup>}
            {otherPeers.length > 0 && <optgroup label="Other completed runs">
              {otherPeers.map(item => <option key={item.id} value={item.id}>{runLabel(item)}</option>)}
            </optgroup>}
          </select></label>}
        </div>
        {confirm === 'run' && <div className="sim-confirm" role="group" aria-label="Confirm run deletion">
          <p>Delete this synthetic run and its retained results?</p>
          <button className="btn btn-secondary btn-sm" type="button" disabled={busy} onClick={() => setConfirm(null)}>Keep run</button>
          <button className="btn btn-secondary btn-sm" type="button" disabled={busy} onClick={() => {
            void perform(async () => {
              await removeSimulation(run.id);
              openRun('');
              await client.invalidateQueries({ queryKey: runsKey });
            }, 'Run deleted.');
          }}>Confirm run deletion</button>
        </div>}
        {active(run) && <p role="status">{run.status === 'queued' ? 'Waiting for the simulation worker.' : 'Computing synthetic trajectories.'}</p>}
        {run.status === 'failed' && <p role="alert">{run.error || 'Simulation failed.'}</p>}
        {compareId && !compareDetail.isError && (compareDetail.isPending || (comparison && active(comparison))) &&
          <p role="status">Loading comparison…</p>}
        {compareId && compareDetail.isError && <p role="alert">{errorText(compareDetail.error)}</p>}
      </>}
    </section>}
    {run?.status === 'completed' && <SimulationResultView key={run.id} run={run} />}
    {run?.status === 'completed' && comparison?.status === 'completed' && <RunComparison current={run} comparison={comparison} />}
  </div>;
}

export default function SimulationWorkspace() {
  const { account, loading } = useAuth();
  if (!account) return <p role="status">{loading ? 'Checking your session…' : 'Sign in to open crowd simulation.'}</p>;
  return <SimulationContent key={`${account.username}:${account.role}:${account.expires_at}`} account={account} />;
}
