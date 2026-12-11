import { useEffect, useMemo, useRef, useState } from 'react';
import { apiClient, type JobResponse } from '../../api/client';
import { useAuth } from '../../providers/AuthProvider';
import { ObservationStage, type Observation } from './ObservationStage';
import type { Track } from './operations';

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
  const epochRef = useRef(0);
  const tracks = useMemo(() => {
    const byFrame = new Map<number, Track[]>();
    for (const row of result.mot_predictions ?? []) {
      const frame = byFrame.get(row.frame);
      if (frame) frame.push(row);
      else byFrame.set(row.frame, [row]);
    }
    return byFrame;
  }, [result.mot_predictions]);

  const countsByFrame = useMemo(() => new Map(result.timeline.map(entry => [
    entry.source_frame_index ?? entry.frame_index, entry.density_assisted_count ?? entry.active_tracks ?? entry.pedestrian_count,
  ])), [result.timeline]);

  useEffect(() => {
    const media = video.current;
    if (!media) return;
    const backing = document.createElement('canvas');
    const context = backing.getContext('2d');
    let callback = 0;
    let lastFrame = 0;
    const paint = (timestamp: number) => {
      const index = Math.round(timestamp * meta.fps) + 1;
      if (!context || media.seeking || !media.videoWidth || (index - 1) % step !== 0 || index === lastFrame) return;
      lastFrame = index;
      const scale = Math.min(1, 800 / media.videoWidth, 450 / media.videoHeight);
      backing.width = Math.max(1, Math.round(media.videoWidth * scale));
      backing.height = Math.max(1, Math.round(media.videoHeight * scale));
      context.drawImage(media, 0, 0, backing.width, backing.height);
      setObservation({
        sequence: index, sequence_step: step, epoch: epochRef.current, timestamp_s: timestamp,
        observed_interval_s: step / meta.fps, width: meta.width, height: meta.height, tracks: tracks.get(index) ?? [],
        jpeg: backing.toDataURL('image/jpeg', 0.72).split(',')[1],
      });
    };
    const onFrame: VideoFrameRequestCallback = (_, info) => {
      paint(info.mediaTime);
      callback = media.requestVideoFrameCallback(onFrame);
    };
    const seeking = () => {
      epochRef.current++;
      lastFrame = 0;
      setObservation(null);
    };
    const seeked = () => paint(media.currentTime);
    media.addEventListener('seeking', seeking);
    media.addEventListener('seeked', seeked);
    media.addEventListener('loadeddata', seeked);
    callback = media.requestVideoFrameCallback(onFrame);
    return () => {
      media.pause();
      media.cancelVideoFrameCallback(callback);
      media.removeEventListener('seeking', seeking);
      media.removeEventListener('seeked', seeked);
      media.removeEventListener('loadeddata', seeked);
    };
  }, [meta.fps, meta.height, meta.width, step, tracks]);

  return <section className="m96-recorded-review" aria-label="Recorded operational review">
    <p>Saved geometry is measured across all analyzed frames. Play at half speed or seek to review the source evidence.</p>
    <video ref={video} src={apiClient.getSourceVideoUrl(job.job_id)} muted playsInline preload="auto" hidden
      onLoadedMetadata={event => { event.currentTarget.playbackRate = 0.5; setDuration(event.currentTarget.duration); }}
      onError={() => setError('The original video could not be played by this browser.')}
      onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onTimeUpdate={event => setTime(event.currentTarget.currentTime)} />
    <ObservationStage recorded observation={observation} fresh={Boolean(observation)} artifact={{ kind: 'job', id: job.job_id }}
      kpis={[observation ? countsByFrame.get(observation.sequence) : null,
        result.mot_predictions?.length ? observation?.tracks.length : null, null]} recordOperations={account?.role !== 'viewer'}
      videoActions={<>
      <button type="button" className="btn btn-primary" disabled={!duration || Boolean(error)} onClick={() => {
        if (playing) video.current?.pause();
        else void video.current?.play().catch(() => setError('The browser could not play this video.'));
      }}>{playing ? 'Pause footage' : 'Play footage'}</button>
      <label>Seek footage <input type="range" min="0" max={duration} step={step / meta.fps} value={time} disabled={!duration}
        onChange={event => { if (video.current) video.current.currentTime = event.target.valueAsNumber; }} /></label>
      <span>{time.toFixed(2)} s</span>
      </>} />
    {error && <p role="alert">{error}</p>}
  </section>;
}
