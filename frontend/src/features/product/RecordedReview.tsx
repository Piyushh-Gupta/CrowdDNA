import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { apiClient, type JobResponse } from '../../api/client';
import { useAuth } from '../../providers/AuthProvider';
import { ObservationStage, type Observation } from './ObservationStage';
import type { OperationalTelemetry } from './operationalArchive';
import type { PassageGateConfig, SelectedTrackIdentity } from './passageAnalytics';
import { PassageWorkspace } from './PassageWorkspace';
import { loadSpatialWindow, useSpatialPlayback } from './spatialPlayback';
import { useSpatialPanel } from './SpatialPanel';
import { TwinInspector, TwinMetrics } from './TwinWorkspace';
import { SceneEditor, SceneFootageOverlay } from './SceneLayoutEditor';

export function RecordedReview({ job, primary = false }: { job: JobResponse; primary?: boolean }) {
  const [open, setOpen] = useState(false);
  const result = job.result;
  const source = Boolean(result?.metadata?.fps && result.has_source_video);
  if (!source && !primary) return null;
  if (primary) return source ? <RecordedPlayer key={job.job_id} job={job} /> : <ObservationStage recorded fresh={false} observation={null}
    artifact={{ kind: 'job', id: job.job_id }} recordOperations={false}
    kpis={[result?.peak_count, null, null]}
    fallbackVideo={result?.output_video_path ? <video className="monitor-video-fallback" controls preload="metadata"
      src={apiClient.getVideoUrl(job.job_id)} aria-label="Annotated recording" /> : undefined} />;
  return <details className="m96-panel" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Review counting lines and zones on source footage</summary>
    {open && <RecordedPlayer key={job.job_id} job={job} />}
  </details>;
}

function RecordedPlayer({ job }: { job: JobResponse }) {
  const { account } = useAuth();
  const result = job.result!;
  const meta = result.metadata!;
  const step = Math.max(meta.sample_rate, 1);
  const video = useRef<HTMLVideoElement>(null);
  const [observation, setObservation] = useState<Observation | null>(null);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState('');
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [count, setCount] = useState<number | null>(null);
  const backingRef = useRef<HTMLCanvasElement | null>(null);
  const [selectedTrack, setSelectedTrack] = useState<(SelectedTrackIdentity & { generation?: number }) | null>(null);
  const [opsTelemetry, setOpsTelemetry] = useState<OperationalTelemetry>({});
  const [opsTelemetryReady, setOpsTelemetryReady] = useState(false);
  const [gates, setGates] = useState<PassageGateConfig | null>(null);
  const [speed, setSpeed] = useState(1);
  const [peakStatus, setPeakStatus] = useState('');
  const [jumping, setJumping] = useState(false);
  const peakRequest = useRef<AbortController | null>(null);
  useEffect(() => () => peakRequest.current?.abort(), []);
  const handleTelemetryChange = useCallback((telemetry: OperationalTelemetry, ready: boolean) => {
    setOpsTelemetry(telemetry);
    setOpsTelemetryReady(ready);
  }, []);
  const handleSelectTrack = useCallback((next: SelectedTrackIdentity | null) => {
    setSelectedTrack(next);
  }, []);
  const spatial = useSpatialPanel(1.75 * step / meta.fps, job.job_id, {
    media: video,
    selectedTrack: selectedTrack?.track_id ?? null,
    shapes: opsTelemetry.active?.shapes,
    gates,
    heatmaps: opsTelemetry.heatmaps,
    incidents: opsTelemetry.incidents,
    telemetryRevision: opsTelemetry.active?.revision,
    currentSeconds: time,
    onSelect: id => {
      const sample = spatial.frame?.selection?.[0] ?? spatial.frame?.motion?.[0];
      handleSelectTrack({
        track_id: id,
        epoch: sample?.observation.epoch,
        generation: spatial.frame?.generation,
      });
    },
  });
  const editor = spatial.editor;
  useSpatialPlayback(video, { kind: 'job', id: job.job_id }, (selected, media, generation, decoded) => {
    spatial.publish(selected, generation, decoded);
    if (spatial.open && decoded) setTime(decoded.mediaUs / 1e6);
    setCount(selected?.[0].count ?? null);
    if (!selected) {
      setObservation(null);
      return;
    }
    const [frame, scene] = selected;
    const { width, height } = scene.image_size;
    if (media.videoWidth !== width || media.videoHeight !== height) {
      setObservation(null);
      return;
    }
    if (spatial.open) {
      // The synchronized workspace keeps the native decoder visible under its SVG overlay.
      setObservation(null);
      return;
    }
    const backing = backingRef.current ??= document.createElement('canvas');
    const context = backing.getContext('2d');
    if (!context) {
      setObservation(null);
      return;
    }
    const scale = Math.min(1, 800 / width, 450 / height);
    backing.width = Math.max(1, Math.round(width * scale));
    backing.height = Math.max(1, Math.round(height * scale));
    context.drawImage(media, 0, 0, backing.width, backing.height);
    setObservation({
      sequence: frame.observation.ordinal, sequence_step: frame.observation.sample_step,
      epoch: frame.observation.epoch, playback_generation: generation, timestamp_s: frame.observation.seconds,
      evidence_time_s: frame.analysis_seconds, evidence_frame: frame.sequence, observed_interval_s: step / meta.fps,
      width, height, tracks: frame.boxes, jpeg: backing.toDataURL('image/jpeg', 0.72).split(',')[1],
    });
  });

  const exact = spatial.frame?.selection?.[0];
  const last = spatial.frame?.lastObserved;
  const activeEpoch = (exact ?? last)?.observation.epoch;
  const activeGeneration = spatial.frame?.generation ?? 0;
  const selected = selectedTrack && (selectedTrack.epoch === undefined || activeEpoch === undefined || selectedTrack.epoch === activeEpoch)
    ? { id: selectedTrack.track_id, epoch: selectedTrack.epoch ?? activeEpoch ?? 0, generation: selectedTrack.generation ?? activeGeneration }
    : null;
  const schematic = spatial.frame?.historyScene?.plane.mode !== 'ground_plane';
  const zones = schematic ? editor.layout.areas.filter(area => area.zone) : [];
  const startEdit = () => {
    video.current?.pause();
    editor.begin();
  };
  const peak = useMemo(() => {
    let best: { sequence: number; seconds: number; count: number } | undefined;
    for (const row of result.timeline) {
      const count = row.density_assisted_count ?? row.active_tracks ?? row.pedestrian_count;
      if (row.status !== 'DETECTOR_ERROR' && row.source_frame_index && row.timestamp_s != null && count != null
          && (!best || count > best.count)) best = { sequence: row.source_frame_index, seconds: row.timestamp_s, count };
    }
    return best;
  }, [result.timeline]);
  const seek = (at: number) => {
    peakRequest.current?.abort();
    setJumping(false);
    setPeakStatus('');
    if (video.current && Math.abs(video.current.currentTime - at) > 0.000002) video.current.currentTime = at;
  };
  const jump = async () => {
    if (!peak || !video.current) return;
    peakRequest.current?.abort();
    const request = new AbortController();
    peakRequest.current = request;
    setJumping(true);
    setPeakStatus('');
    const second = Math.floor(peak.seconds);
    try {
      for (const windowSecond of [second, second - 1, second + 1, second - 2, second + 2]) {
        if (windowSecond < 0 || windowSecond >= duration) continue;
        const page = await loadSpatialWindow({ kind: 'job', id: job.job_id }, windowSecond * 1_000_000, request.signal);
        const match = page.frames.find(row => row.sequence === peak.sequence && row.observation.valid);
        if (!match) continue;
        request.signal.throwIfAborted();
        if (video.current) video.current.currentTime = match.media_us / 1_000_000;
        return;
      }
      setPeakStatus('An exact source timestamp for the saved peak is unavailable.');
    } catch {
      if (!request.signal.aborted) setPeakStatus('The saved peak timestamp could not be loaded.');
    } finally {
      if (peakRequest.current === request) setJumping(false);
    }
  };
  const togglePlay = () => {
    if (playing) video.current?.pause();
    else void video.current?.play().catch(() => setError('The browser could not play this video.'));
  };
  const play = <button type="button" className="btn btn-primary" disabled={!duration || Boolean(error)} onClick={togglePlay}>
    {playing ? 'Pause footage' : 'Play footage'}</button>;
  const scrub = <input aria-label="Seek footage" type="range" min="0" max={duration} step="0.001" value={time}
    disabled={!duration} onChange={event => seek(event.target.valueAsNumber)} />;

  return <section className={spatial.open ? 'm96-recorded-review twin-open' : 'm96-recorded-review'}
    aria-label="Recorded operational review">
    {!spatial.open && <p>Saved geometry is measured across all analyzed frames. Play or seek to review the source evidence.</p>}
    {spatial.open && <TwinMetrics exact={exact} last={last} peak={peak?.count} total={result.timeline.length} zones={zones} />}
    <div className="twin-grid">
      <div className="twin-camera">
        <ObservationStage recorded synchronized={spatial.open} observation={spatial.open ? null : observation}
          fresh={!spatial.open && Boolean(observation)}
          artifact={{ kind: 'job', id: job.job_id }}
          onTelemetryChange={handleTelemetryChange}
          kpis={[observation ? count : null, observation?.tracks.length, null]} recordOperations={account?.role !== 'viewer'}
          keepFallbackVideo fallbackVideo={<video ref={video} className="monitor-video-fallback"
            src={apiClient.getSourceVideoUrl(job.job_id)} muted playsInline preload="auto" aria-label="Original source recording"
            onLoadedMetadata={event => { event.currentTarget.playbackRate = speed; setDuration(event.currentTarget.duration); }}
            onError={() => setError('The original video could not be played by this browser.')}
            onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
            onTimeUpdate={event => setTime(event.currentTarget.currentTime)} />}
          sourceOverlay={spatial.open ? tracking => <SceneFootageOverlay {...editor} editing={editor.editing && !editor.saving}
            width={meta.width} height={meta.height} exact={exact} motion={spatial.frame?.motion} media={video}
            trackId={tracking ? selected?.id : undefined} showTracks={tracking}
            onSelectTrack={id => handleSelectTrack({ track_id: id, epoch: activeEpoch })} /> : undefined}
          videoActions={spatial.open ? schematic && account?.role !== 'viewer' &&
            <button className="btn btn-secondary" type="button" disabled={!editor.ready || editor.editing || !duration}
              onClick={startEdit}>Edit scene layout</button>
            : <>{play}<label>Seek footage {scrub}</label><span>{time.toFixed(2)} s</span></>} />
        {spatial.open && editor.editing && <SceneEditor {...editor} busy={editor.saving} save={() => void editor.save()} />}
        {spatial.open && editor.status && <p className="twin-layout-status" role="status">{editor.status}</p>}
        {spatial.open && <TwinInspector exact={exact} last={last} motion={spatial.frame?.motion} zones={zones} selected={selected} />}
      </div>
      {spatial.panel}
    </div>
    {spatial.open && <>
      <div className="twin-playback" aria-label="Synchronized spatial playback">
        {play}<output>{time.toFixed(2)} / {duration.toFixed(2)} s</output>{scrub}
        <label>Speed <select value={speed} onChange={event => {
          const rate = Number(event.target.value);
          setSpeed(rate);
          if (video.current) video.current.playbackRate = rate;
        }}>
          {[.25, .5, 1, 1.5, 2].map(rate => <option key={rate} value={rate}>{rate}×</option>)}
        </select></label>
        <button type="button" className="btn btn-secondary" disabled={!peak || !duration || jumping} onClick={() => void jump()}>
          {jumping ? 'Locating peak…' : 'Jump to peak'}</button>
      </div>
      {peakStatus && <p role="status">{peakStatus}</p>}
      <PassageWorkspace
        artifact={{ kind: 'job', id: job.job_id }}
        shapes={opsTelemetry.active?.shapes ?? []}
        revision={opsTelemetry.active?.revision}
        telemetryReady={opsTelemetryReady}
        canEdit={account?.role !== 'viewer'}
        currentTime={time}
        selectedTrack={selectedTrack}
        incidents={opsTelemetry.incidents}
        onSelectTrack={handleSelectTrack}
        onSeek={seek}
        onGatesSaved={setGates}
      />
    </>}
    {error && <p role="alert">{error}</p>}
  </section>;
}
