import { apiClient } from '../../api/client';
import type { ForecastModelName, PredictiveAnalysisResponse, PredictiveEvaluationReport } from './types';

export interface PredictiveAnalyzeQuery {
  job_id?: string;
  session_id?: string;
  camera_id?: string;
  zone_id?: string;
  horizon_s?: number;
  step_s?: number;
  model_name?: ForecastModelName;
  z_threshold?: number;
  persistence_s?: number;
}

export function analyzePredictive(
  params: PredictiveAnalyzeQuery,
  signal?: AbortSignal,
): Promise<PredictiveAnalysisResponse> {
  const qs = new URLSearchParams();
  if (params.job_id) qs.set('job_id', params.job_id);
  if (params.session_id) qs.set('session_id', params.session_id);
  if (params.camera_id) qs.set('camera_id', params.camera_id);
  if (params.zone_id) qs.set('zone_id', params.zone_id);
  if (params.horizon_s !== undefined) qs.set('horizon_s', String(params.horizon_s));
  if (params.step_s !== undefined) qs.set('step_s', String(params.step_s));
  if (params.model_name) qs.set('model_name', params.model_name);
  if (params.z_threshold !== undefined) qs.set('z_threshold', String(params.z_threshold));
  if (params.persistence_s !== undefined) qs.set('persistence_s', String(params.persistence_s));
  return apiClient.get<PredictiveAnalysisResponse>(`/api/predictive/analyze?${qs.toString()}`, signal);
}

export function getPredictiveEvaluation(signal?: AbortSignal): Promise<PredictiveEvaluationReport> {
  return apiClient.get<PredictiveEvaluationReport>('/api/predictive/evaluation', signal);
}

export function rerunPredictiveEvaluation(): Promise<PredictiveEvaluationReport> {
  return apiClient.post<PredictiveEvaluationReport>('/api/predictive/evaluation/run');
}
