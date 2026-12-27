import { lazy, type ReactNode } from 'react';

const Fallback = () => (
  <div className="card" style={{ padding: '40px', fontFamily: 'var(--font-mono)', textAlign: 'center' }}>
    <div style={{ fontSize: '15px', fontWeight: 700, color: 'var(--color-ink)' }}>
      LOADING WORKSPACE MODULE...
    </div>
  </div>
);

export const Overview = lazy(() =>
  import('../features/overview/pages/index').catch(() => ({ default: Fallback }))
);
export const Dashboard = lazy(() =>
  import('../features/dashboard/pages/index').catch(() => ({ default: Fallback }))
);
export const Inference = lazy<(props: { sourcePicker?: ReactNode }) => ReactNode>(() =>
  import('../features/inference/pages/index').catch(() => ({ default: Fallback }))
);
export const Analytics = lazy(() =>
  import('../features/analytics/pages/index').catch(() => ({ default: Fallback }))
);
export const Spatial = lazy(() =>
  import('../features/spatial/pages/index').catch(() => ({ default: Fallback }))
);
export const History = lazy(() =>
  import('../features/history/HistoryWorkspace').catch(() => ({ default: Fallback }))
);
export const Models = lazy(() =>
  import('../features/models/pages/index').catch(() => ({ default: Fallback }))
);
export const Live = lazy(() =>
  import('../features/live/pages/index').catch(() => ({ default: Fallback }))
);
export const Cameras = lazy(() =>
  import('../features/cameras/pages/index').catch(() => ({ default: Fallback }))
);
export const Venues = lazy(() =>
  import('../features/venues/pages/index').catch(() => ({ default: Fallback }))
);
export const Queues = lazy(() =>
  import('../features/queues/QueueWorkspace').catch(() => ({ default: Fallback }))
);
export const Simulation = lazy(() =>
  import('../features/simulation/SimulationWorkspace').catch(() => ({ default: Fallback }))
);
export const Assistant = lazy(() =>
  import('../features/assistant/AssistantWorkspace').catch(() => ({ default: Fallback }))
);
export const Wall = lazy(() =>
  import('../features/wall/pages/index').catch(() => ({ default: Fallback }))
);
export const Settings = lazy(() =>
  import('../features/settings/pages/index').catch(() => ({ default: Fallback }))
);
export const Admin = lazy(() =>
  import('../features/admin/AdminWorkspace').catch(() => ({ default: Fallback }))
);
export const Workflows = Inference;
export const Explainability = Analytics;
