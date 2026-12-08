import { AuthProvider } from './providers/AuthProvider';
import { QueryProvider } from './providers/QueryProvider';
import { ThemeProvider } from './providers/ThemeProvider';
import { NotificationProvider } from './providers/NotificationProvider';
import { ModalProvider } from './providers/ModalProvider';
import { RealtimeProvider } from './providers/RealtimeProvider';
import { AppRouter } from './routing/index';
import { SignInGate } from './features/auth/SignInGate';

function App() {
  return (
    <ThemeProvider>
      <AuthProvider>
        <SignInGate>
          <QueryProvider>
            <NotificationProvider>
              <ModalProvider>
                <RealtimeProvider>
                  <AppRouter />
                </RealtimeProvider>
              </ModalProvider>
            </NotificationProvider>
          </QueryProvider>
        </SignInGate>
      </AuthProvider>
    </ThemeProvider>
  );
}
export default App;
