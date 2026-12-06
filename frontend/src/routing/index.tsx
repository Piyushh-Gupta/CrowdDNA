import React, { Suspense } from 'react';
import { BrowserRouter, Routes, Route, Link } from 'react-router-dom';
import { ProtectedRoute } from './ProtectedRoute';
import * as Lazy from './lazy';
import { featureFlags } from '../config/featureFlags';

export class GlobalErrorBoundary extends React.Component<{children: React.ReactNode}, {hasError: boolean}> {
  state = { hasError: false };
  static getDerivedStateFromError() { return { hasError: true }; }
  render() {
    if (this.state.hasError) return <div role="alert">Something went wrong.</div>;
    return this.props.children;
  }
}

const NotFound = () => <div>404 Not Found</div>;
const Login = () => <div>Login Page</div>;

export const AppRouter = () => (
  <BrowserRouter>
    <GlobalErrorBoundary>
      <Suspense fallback={<div aria-busy="true">Loading...</div>}>
        <div className="app-layout">
          <nav className="sidebar" aria-label="Main Navigation">
            <div className="sidebar-brand">
              <span className="sidebar-logo">🧬</span>
              <h2>CrowdDNA <span className="sidebar-badge">v1.0</span></h2>
            </div>
            <ul>
              <li><Link to="/">📊 Overview</Link></li>
              <li><Link to="/inference">🎥 Video Analysis</Link></li>
              <li><Link to="/history">📜 Job History</Link></li>
              <li><Link to="/models">🧠 Model Center</Link></li>
              <li><Link to="/live">📡 Live Monitor</Link></li>
              <li><Link to="/settings">⚙️ Settings</Link></li>
              <li><Link to="/workflows">⚡ Workflows</Link></li>
              {featureFlags.enableExplainability && <li><Link to="/explainability">🔍 Explainability</Link></li>}
            </ul>
          </nav>
          <main className="content">
            <Routes>
              <Route path="/login" element={<Login />} />
              <Route path="/" element={<Lazy.Dashboard />} />
              <Route path="/dashboard" element={<Lazy.Dashboard />} />
              <Route path="/inference" element={<Lazy.Inference />} />
              <Route path="/history" element={<Lazy.History />} />
              <Route path="/models" element={<Lazy.Models />} />
              <Route path="/live" element={<Lazy.Live />} />
              <Route path="/settings" element={<Lazy.Settings />} />
              <Route path="/workflows" element={<ProtectedRoute><Lazy.Workflows /></ProtectedRoute>} />
              {featureFlags.enableExplainability && <Route path="/explainability" element={<ProtectedRoute><Lazy.Explainability /></ProtectedRoute>} />}
              <Route path="*" element={<NotFound />} />
            </Routes>
          </main>
        </div>
      </Suspense>
    </GlobalErrorBoundary>
  </BrowserRouter>
);
