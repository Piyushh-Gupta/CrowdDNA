export class RealtimeClient {
  private url: string;
  private es: EventSource | null = null;
  private listeners: Map<string, Array<(payload: unknown) => void>> = new Map();
  private isVisible: boolean = true;
  private enabled = false;
  private visibilityChanged = () => {
    this.isVisible = document.visibilityState === 'visible';
    if (this.isVisible && !this.es && this.enabled) this.connect();
  };

  constructor(url: string) {
    this.url = url;
  }

  connect() {
    this.enabled = true;
    document.addEventListener('visibilitychange', this.visibilityChanged);
    if (this.es || !this.isVisible || typeof EventSource === 'undefined') return;
    try {
      this.es = new EventSource(this.url, { withCredentials: true });
      this.es.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          const handlers = this.listeners.get(data.type) || [];
          handlers.forEach((fn) => fn(data.payload));
        } catch {
          // Ignore malformed SSE frame
        }
      };
      this.es.onerror = () => {
        this.disconnect();
      };
    } catch {
      this.disconnect();
    }
  }

  on(type: string, handler: (payload: unknown) => void) {
    const handlers = this.listeners.get(type) || [];
    this.listeners.set(type, [...handlers, handler]);
  }

  off(type: string, handler: (payload: unknown) => void) {
    const handlers = this.listeners.get(type) || [];
    this.listeners.set(type, handlers.filter((h) => h !== handler));
  }

  disconnect() {
    this.enabled = false;
    document.removeEventListener('visibilitychange', this.visibilityChanged);
    if (this.es) {
      this.es.close();
      this.es = null;
    }
  }
}
