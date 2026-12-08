import React, { useEffect, useState } from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import { apiClient } from '../../api/client';
import { useAuth } from '../../providers/AuthProvider';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', end: true },
  { to: '/video-analysis', label: 'Video Analysis', end: false },
  { to: '/analytics', label: 'Analytics', end: false },
  { to: '/spatial', label: 'Spatial', end: false },
  { to: '/models', label: 'Model Center', end: false },
  { to: '/live', label: 'Live Monitor', end: false },
  { to: '/history', label: 'History', end: false },
  { to: '/settings', label: 'Settings', end: false },
];

export const Header: React.FC = () => {
  const navigate = useNavigate();
  const { account, logout } = useAuth();
  const [signOutError, setSignOutError] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [deviceBadge, setDeviceBadge] = useState<{
    text: string;
    color: string;
  }>({ text: 'PROBING BACKEND...', color: '#9CA3AF' });

  useEffect(() => {
    let active = true;
    Promise.all([
      apiClient.getReady().catch(() => null),
      apiClient.getSystemDiagnostics().catch(() => null),
    ]).then(([ready, diag]) => {
      if (!active) return;
      if (!ready && !diag) {
        setDeviceBadge({ text: 'API OFFLINE', color: '#EF4444' });
        return;
      }
      const dev = (diag?.device?.selected_device || ready?.device || 'cpu').toLowerCase();
      const gpu = diag?.device?.gpu_name;
      if (dev.startsWith('cuda')) {
        const shortGpu = gpu ? gpu.replace('NVIDIA GeForce ', '').replace(' Laptop GPU', '') : 'CUDA';
        setDeviceBadge({ text: `CUDA • ${shortGpu}`, color: '#10B981' });
      } else {
        setDeviceBadge({ text: 'CPU SAFE MODE', color: '#FEAE0F' });
      }
    });
    return () => {
      active = false;
    };
  }, []);

  return (
    <>
      <header className="top-header" role="banner">
        <div className="brand-section">
          <NavLink to="/" style={{ textDecoration: 'none' }} onClick={() => setMobileOpen(false)}>
            <div className="brand-logo-text">
              <span className="brand-dot" aria-hidden="true" />
              CrowdDNA
            </div>
          </NavLink>
          <div className="hardware-pill" title="Live backend compute status from /health/ready">
            <span
              className="hardware-pulse"
              style={{ backgroundColor: deviceBadge.color }}
              aria-hidden="true"
            />
            <span>{deviceBadge.text}</span>
          </div>
        </div>

        <nav className="header-nav" aria-label="Main Navigation">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
            >
              {item.label}
            </NavLink>
          ))}
        </nav>

        <div className="header-actions">
          {account?.role !== 'viewer' && <button
            type="button"
            className="btn btn-primary btn-sm header-cta-desktop"
            onClick={() => navigate('/video-analysis')}
          >
            Analyze Video
          </button>}
          {account && <button className="btn btn-secondary btn-sm" type="button" onClick={() => {
            setSignOutError(false);
            void logout().catch(() => setSignOutError(true));
          }}>Sign out · {account.role}</button>}
          {signOutError && <span role="alert">Sign out failed. Try again.</span>}
          <button
            type="button"
            className="btn btn-secondary btn-sm mobile-nav-toggle"
            aria-label="Toggle navigation menu"
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen((prev) => !prev)}
            data-testid="mobile-menu-toggle"
          >
            {mobileOpen ? 'Close ✕' : 'Menu ☰'}
          </button>
        </div>
      </header>

      {mobileOpen && (
        <nav className="mobile-nav-drawer" aria-label="Mobile Navigation" data-testid="mobile-nav-drawer">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) => `mobile-nav-link ${isActive ? 'active' : ''}`}
              onClick={() => setMobileOpen(false)}
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      )}
    </>
  );
};
