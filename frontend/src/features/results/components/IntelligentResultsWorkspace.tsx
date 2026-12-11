import { useEffect, useMemo, useState, type FC } from 'react';
import { apiClient } from '../../../api/client';
import type { CombinedDiagnosticReport, JobResponse } from '../../../api/types';
import { synthesizeReportFromJob } from '../insightSynthesis';
import { FrameAnalysisSection } from './FrameAnalysisSection';
import { InteractiveChartsSection } from './InteractiveChartsSection';
import { OverviewSection } from './OverviewSection';
import { ScientificEvidenceSection } from './ScientificEvidenceSection';
import { SpatialAnalysisSection } from './SpatialAnalysisSection';

export type ResultsSectionKey =
  | 'all'
  | 'overview'
  | 'frames'
  | 'graphs'
  | 'spatial'
  | 'science';

export interface IntelligentResultsWorkspaceProps {
  job: JobResponse;
  activeFrameIndex: number;
  onSelectFrame: (idx: number | ((prev: number) => number)) => void;
  isDemoJob?: boolean;
  showExports?: boolean;
}

const TABS: Array<{ key: ResultsSectionKey; label: string }> = [
  { key: 'all', label: 'All Sections' },
  { key: 'overview', label: '1. Overview' },
  { key: 'frames', label: '2. Frame Analysis' },
  { key: 'graphs', label: '3. Graphs & Trends' },
  { key: 'spatial', label: '4. Spatial Analysis' },
  { key: 'science', label: '5. Scientific Evidence' },
];

export const IntelligentResultsWorkspace: FC<IntelligentResultsWorkspaceProps> = ({
  job,
  activeFrameIndex,
  onSelectFrame,
  isDemoJob = false,
  showExports = true,
}) => {
  const [activeTab, setActiveTab] = useState<ResultsSectionKey>('all');
  const [serverReport, setServerReport] = useState<CombinedDiagnosticReport | null>(null);

  const timeline = job.result?.timeline ?? [];
  const metadata = job.result?.metadata ?? null;
  const fps = metadata?.fps && metadata.fps > 0 ? metadata.fps : 25;
  const isCalibrated = Boolean(job.result?.calibration?.is_calibrated);
  const countingMode = String(job.counting_mode || 'discrete_tracking');

  const fallbackReport = useMemo(() => synthesizeReportFromJob(job), [job]);

  useEffect(() => {
    if (!job.job_id || isDemoJob || job.job_id.startsWith('job-demo-')) {
      setServerReport(null);
      return;
    }
    const controller = new AbortController();
    apiClient
      .getJobReport(job.job_id, controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) setServerReport(res);
      })
      .catch(() => {
        if (!controller.signal.aborted) setServerReport(null);
      });
    return () => controller.abort();
  }, [job.job_id, isDemoJob]);

  const report = serverReport ?? fallbackReport;
  const clampedIdx = Math.max(0, Math.min(activeFrameIndex, Math.max(0, timeline.length - 1)));
  const activeFrameEntry = timeline[clampedIdx] ?? null;

  const show = (section: ResultsSectionKey) => activeTab === 'all' || activeTab === section;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }} data-testid="intelligent-results-workspace">
      {/* Unified Navigation Bar & Report Exports */}
      <div className="card" style={{ padding: '14px 18px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
        <div role="tablist" aria-label="Results Sections" style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
          {TABS.map((tab) => (
            <button
              key={tab.key}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.key}
              className={`btn btn-sm ${activeTab === tab.key ? 'btn-primary' : 'btn-outline'}`}
              onClick={() => setActiveTab(tab.key)}
              data-testid={`results-tab-${tab.key}`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {showExports && !isDemoJob && !job.job_id.startsWith('job-demo-') && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
            <a
              href={apiClient.getExportPdfUrl(job.job_id)}
              download={`crowddna_job_${job.job_id}_report.pdf`}
              className="btn btn-primary btn-sm"
              data-testid="download-pdf-btn"
            >
              Download PDF Report
            </a>
            <a href={apiClient.getExportCsvUrl(job.job_id)} download={`crowddna_${job.job_id}.csv`} className="btn btn-outline btn-sm">
              CSV
            </a>
            <a href={apiClient.getExportJsonUrl(job.job_id)} download={`crowddna_${job.job_id}.json`} className="btn btn-outline btn-sm">
              JSON
            </a>
            {(job.result?.has_mot_predictions || (job.result?.mot_predictions && job.result.mot_predictions.length > 0)) && (
              <a href={apiClient.getExportMotUrl(job.job_id)} download={`crowddna_${job.job_id}_mot.txt`} className="btn btn-outline btn-sm">
                MOT
              </a>
            )}
          </div>
        )}
      </div>

      {show('overview') && (
        <OverviewSection
          report={report}
          onJumpToFrame={(idx) => onSelectFrame(idx)}
          onOpenGraphs={() => setActiveTab('graphs')}
          onOpenFrameAnalysis={() => setActiveTab('frames')}
          onOpenScience={() => setActiveTab('science')}
        />
      )}

      {show('frames') && (
        <FrameAnalysisSection
          jobId={job.job_id}
          isDemoJob={isDemoJob || job.job_id.startsWith('job-demo-')}
          outputVideoPath={job.result?.output_video_path}
          hasSourceVideo={Boolean(job.result?.has_source_video || job.result?.source_video_path)}
          hasMotTracks={Boolean(job.result?.has_mot_predictions || (job.result?.mot_predictions && job.result.mot_predictions.length > 0))}
          timeline={timeline}
          fps={fps}
          metadata={metadata}
          motPredictions={job.result?.mot_predictions}
          activeFrameIndex={clampedIdx}
          onFrameScrub={onSelectFrame}
          isCalibrated={isCalibrated}
          countingMode={countingMode}
        />
      )}

      {show('graphs') && (
        <InteractiveChartsSection
          timeline={timeline}
          fps={fps}
          sampleRate={metadata?.sample_rate ?? 1}
          activeFrameIndex={clampedIdx}
          onSelectFrame={(idx) => onSelectFrame(idx)}
          report={report}
          isCalibrated={isCalibrated}
          countingMode={countingMode}
        />
      )}

      {show('spatial') && (
        <SpatialAnalysisSection
          report={report}
          activeFrameEntry={activeFrameEntry}
          frameIndex={clampedIdx}
          fps={fps}
          isCalibrated={isCalibrated}
          modelName={job.result?.model_info?.name}
        />
      )}

      {show('science') && (
        <ScientificEvidenceSection
          report={report}
          calibration={job.result?.calibration}
          modelInfo={job.result?.model_info}
          metadata={metadata}
          activeFrameEntry={activeFrameEntry}
          frameIndex={clampedIdx}
          fps={fps}
        />
      )}
    </div>
  );
};
