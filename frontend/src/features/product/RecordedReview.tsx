import { useRef, useState } from 'react';
import { apiClient, type JobResponse } from '../../api/client';
import { useAuth } from '../../providers/AuthProvider';
import { ObservationStage, type Observation } from './ObservationStage';
import { useSpatialPlayback } from './spatialPlayback';
import { useSpatialPanel } from './SpatialPanel';

export function RecordedReview({ job, primary = false }: { job: JobResponse; primary?: boolean }) {
  const [open, setOpen] = useState(false);
  const result = job.result;
  const source = Boolean(result?.metadata?.fps && result.has_source_video);
  if (!source && !primary) return null;
  if (primary) return source ? <RecordedPlayer job={job} /> : <ObservationStage recorded fresh={false} observation={null}
    artifact={{ kind: 'job', id: job.job_id }} recordOperations={false}
    kpis={[result?.peak_count, null, null]}
    fallbackVideo={result?.output_video_path ? <video className="monitor-video-fallback" controls preload="metadata"
      src={apiClient.getVideoUrl(job.job_id)} aria-label="Annotated recording" /> : undefined} />;
  return <details className="m96-panel" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Review counting lines and zones on source footage</summary>
    {open && <RecordedPlayer job={job} />}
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
  const spatial = useSpatialPanel(1.75 * step / meta.fps, job.job_id);
  useSpatialPlayback(video, { kind: 'job', id: job.job_id }, (selected, media, generation) => {
    spatial.publish(selected, generation);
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

  return <section className="m96-recorded-review" aria-label="Recorded operational review">
    <p>Saved geometry is measured across all analyzed frames. Play at half speed or seek to review the source evidence.</p>
    <ObservationStage recorded observation={observation} fresh={Boolean(observation)} artifact={{ kind: 'job', id: job.job_id }}
      kpis={[observation ? count : null, observation?.tracks.length, null]} recordOperations={account?.role !== 'viewer'}
      keepFallbackVideo fallbackVideo={<video ref={video} className="monitor-video-fallback"
        src={apiClient.getSourceVideoUrl(job.job_id)} muted playsInline preload="auto" aria-label="Original source recording"
        onLoadedMetadata={event => { event.currentTarget.playbackRate = 0.5; setDuration(event.currentTarget.duration); }}
        onError={() => setError('The original video could not be played by this browser.')}
        onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
        onTimeUpdate={event => setTime(event.currentTarget.currentTime)} />}
      videoActions={<>
      <button type="button" className="btn btn-primary" disabled={!duration || Boolean(error)} onClick={() => {
        if (playing) video.current?.pause();
        else void video.current?.play().catch(() => setError('The browser could not play this video.'));
      }}>{playing ? 'Pause footage' : 'Play footage'}</button>
      <label>Seek footage <input type="range" min="0" max={duration} step="0.001" value={time} disabled={!duration}
        onChange={event => { if (video.current) video.current.currentTime = event.target.valueAsNumber; }} /></label>
      <span>{time.toFixed(2)} s</span>
      </>} />
    {spatial.panel}
    {error && <p role="alert">{error}</p>}
  </section>;
}
