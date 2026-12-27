import React, { Suspense } from 'react';
import { BrowserRouter, Routes, Route, Navigate, Link } from 'react-router-dom';
import { Monitoring, ProductEvents, ProductHelp, ProductOverview, ProductReports, ProductShell } from '../features/product/Product';
import * as Lazy from './lazy';

export class GlobalErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; error: Error | null }
> {
  override state = { hasError: false, error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error };
  }

  override render() {
    if (this.state.hasError) {
      return (
        <div className="card" style={{ margin: '32px', padding: '24px' }} role="alert">
          <h2 style={{ fontFamily: 'var(--font-mono)', color: 'var(--color-status-critical-text)', marginTop: 0 }}>
            APPLICATION RUNTIME ERROR
          </h2>
          <pre style={{ backgroundColor: 'var(--color-surface)', padding: '14px', overflow: 'auto', fontSize: '12px' }}>
            {this.state.error?.message || 'Unexpected rendering error.'}
          </pre>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => window.location.reload()}
          >
            Reload Application
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

const NotFound = () => (
  <div className="card" style={{ padding: '48px', textAlign: 'center' }}>
    <div style={{ fontFamily: 'var(--font-mono)', fontSize: '12px', color: 'var(--color-text-secondary)' }}>
      HTTP 404 // UNKNOWN ROUTE
    </div>
    <h2 style={{ fontSize: '26px', margin: '8px 0 12px', color: 'var(--color-ink)' }}>
      Workspace Route Not Found
    </h2>
    <p style={{ color: 'var(--color-text-secondary)', marginBottom: '20px', fontSize: '14px' }}>
      The requested CrowdDNA route does not exist.
    </p>
    <Link to="/" className="btn btn-primary">
      Return to Overview
    </Link>
  </div>
);

export const AppRouter = () => (
  <BrowserRouter>
    <GlobalErrorBoundary>
      <ProductShell>
            <Suspense
              fallback={
                <div
                  className="card"
                  style={{
                    padding: '40px',
                    fontFamily: 'var(--font-mono)',
                    textAlign: 'center',
                    color: 'var(--color-text-secondary)',
                  }}
                  aria-busy="true"
                >
                  LOADING WORKSPACE...
                </div>
              }
            >
              <Routes>
                <Route path="/" element={<ProductOverview />} />
                <Route path="/overview" element={<Navigate to="/" replace />} />
                <Route path="/monitoring" element={<Monitoring />} />
                <Route path="/wall" element={<Lazy.Wall />} />
                <Route path="/monitoring/wall" element={<Navigate to="/wall" replace />} />
                <Route path="/cameras" element={<Lazy.Cameras />} />
                <Route path="/venues" element={<Lazy.Venues />} />
                <Route path="/queues" element={<Lazy.Queues />} />
                <Route path="/simulation" element={<Lazy.Simulation />} />
                <Route path="/assistant" element={<Lazy.Assistant />} />
                <Route path="/logs" element={<ProductEvents />} />
                <Route path="/events" element={<ProductEvents />} />
                <Route path="/reports" element={<ProductReports />} />
                <Route path="/about" element={<ProductHelp about />} />
                <Route path="/help" element={<ProductHelp />} />
                <Route path="/video-analysis" element={<Lazy.Inference />} />
                <Route path="/inference" element={<Lazy.Inference />} />
                <Route path="/dashboard" element={<Lazy.Dashboard />} />
                <Route path="/analytics" element={<Lazy.Analytics />} />
                <Route path="/spatial" element={<Lazy.Spatial />} />
                <Route path="/models" element={<Lazy.Models />} />
                <Route path="/live" element={<Lazy.Live />} />
                <Route path="/history" element={<Lazy.History />} />
                <Route path="/settings" element={<Lazy.Settings />} />
                <Route path="/admin" element={<Lazy.Admin />} />
                <Route path="/workflows" element={<Navigate to="/video-analysis" replace />} />
                <Route path="/explainability" element={<Navigate to="/analytics" replace />} />
                <Route path="*" element={<NotFound />} />
              </Routes>
            </Suspense>
      </ProductShell>
    </GlobalErrorBoundary>
  </BrowserRouter>
);
