import type { FC } from 'react';
import type {
  CalibrationStatusDTO,
  CombinedDiagnosticReport,
  ModelInfoDTO,
  TimelineEntryDTO,
  VideoMetadataDTO,
} from '../../../api/types';
import { CalibrationBanner } from '../../dashboard/components/CalibrationBanner';
import { CrowdIntelligenceCard } from '../../dashboard/components/CrowdIntelligenceCard';
import { VideoMetadataCard } from '../../dashboard/components/VideoMetadataCard';

export interface ScientificEvidenceSectionProps {
  report: CombinedDiagnosticReport;
  calibration?: CalibrationStatusDTO | null;
  modelInfo?: ModelInfoDTO | null;
  metadata?: VideoMetadataDTO | null;
  activeFrameEntry: TimelineEntryDTO | null;
  frameIndex: number;
  fps: number;
}

export const ScientificEvidenceSection: FC<ScientificEvidenceSectionProps> = ({
  report,
  calibration,
  modelInfo,
  metadata,
  activeFrameEntry,
  frameIndex,
  fps,
}) => {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }} data-testid="results-scientific-section">
      <CalibrationBanner calibration={calibration} modelInfo={modelInfo} />

      <CrowdIntelligenceCard
        activeFrameEntry={activeFrameEntry}
        frameIndex={frameIndex}
        fps={fps}
        metadata={metadata}
      />

      <VideoMetadataCard metadata={metadata} />

      <section className="card" style={{ padding: '18px 20px' }}>
        <h3 className="card-title" style={{ marginTop: 0 }}>Measurement Reliability &amp; Scientific Limitations</h3>
        <ul style={{ margin: '6px 0 0', paddingLeft: '18px', display: 'grid', gap: '6px', fontSize: '13px' }}>
          {report.reliability_and_limitations.map((item, i) => (
            <li key={i}>{item}</li>
          ))}
        </ul>
        <p className="caption" style={{ margin: '10px 0 0' }}>{report.epistemic_notice}</p>
      </section>
    </div>
  );
};
