import { faBell } from '@fortawesome/free-solid-svg-icons';
import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { useAuth } from '../../../providers/AuthProvider';
import { listNotifications, markAllNotificationsRead, markNotificationRead } from '../api';
import '../alerts.css';
import type { NotificationItem } from '../types';

export function NotificationBell() {
  const { account } = useAuth();
  const canWrite = account?.role === 'admin' || account?.role === 'operator';
  const [open, setOpen] = useState(false);
  const [unreadCount, setUnreadCount] = useState(0);
  const [items, setItems] = useState<NotificationItem[]>([]);

  const refresh = useCallback(async (signal?: AbortSignal) => {
    if (!account) return;
    try {
      const res = await listNotifications(false, signal);
      if (res && typeof res.unread_count === 'number') {
        setUnreadCount(res.unread_count);
        setItems(Array.isArray(res.items) ? res.items : []);
      }
    } catch {
      // Defensive fallback when offline or unmocked in isolated component tests
    }
  }, [account]);

  useEffect(() => {
    if (!account) return;
    const controller = new AbortController();
    void refresh(controller.signal);
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void refresh(controller.signal);
      }
    }, 10000);
    return () => {
      window.clearInterval(timer);
      controller.abort();
    };
  }, [account, refresh]);

  const [bx, by, , , bpath] = faBell.icon;

  return (
    <div className="alerts-bell-wrap">
      <button
        type="button"
        className="icon-button alerts-bell-btn"
        aria-label={`Notifications (${unreadCount} unread)`}
        aria-expanded={open}
        title="Alert notifications"
        onClick={() => {
          const next = !open;
          setOpen(next);
          if (next) void refresh();
        }}
      >
        <svg viewBox={`0 0 ${bx} ${by}`} width="16" height="16" aria-hidden="true">
          <path fill="currentColor" d={Array.isArray(bpath) ? bpath[0] : bpath} />
        </svg>
        {unreadCount > 0 && (
          <span className="alerts-bell-count" data-testid="notification-unread-badge">
            {unreadCount > 99 ? '99+' : unreadCount}
          </span>
        )}
      </button>

      {open && (
        <div className="alerts-bell-popover" role="region" aria-label="In-app alert notifications">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <strong style={{ fontSize: '0.84rem' }}>Notifications ({unreadCount} unread)</strong>
            {canWrite && unreadCount > 0 && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => {
                  void markAllNotificationsRead().then(() => refresh()).catch(() => {});
                }}
              >
                Mark all read
              </button>
            )}
          </div>
          {items.length === 0 ? (
            <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--muted)' }}>
              No alert notifications for this account.
            </p>
          ) : (
            <div style={{ display: 'grid', gap: '8px', maxHeight: '300px', overflowY: 'auto' }}>
              {items.slice(0, 8).map((item) => (
                <div
                  key={item.id}
                  className={`alerts-bell-item ${!item.read ? 'is-unread' : ''}`}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px' }}>
                    <strong style={{ fontSize: '0.8rem' }}>{item.title}</strong>
                    <span className={`alerts-badge sev-${item.severity}`}>{item.severity}</span>
                  </div>
                  {item.summary && (
                    <span style={{ fontSize: '0.74rem', color: 'var(--muted)' }}>
                      {item.summary}
                    </span>
                  )}
                  <div className="alerts-actions-bar">
                    <Link
                      className="btn btn-secondary btn-sm"
                      to={`/logs?incident=${encodeURIComponent(item.incident_id)}`}
                      onClick={() => setOpen(false)}
                    >
                      Inspect
                    </Link>
                    {canWrite && !item.read && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => {
                          void markNotificationRead(item.id).then(() => refresh()).catch(() => {});
                        }}
                      >
                        Mark read
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
