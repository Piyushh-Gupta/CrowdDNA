import { Link, useSearchParams } from 'react-router-dom';
import JobHistoryPage from './pages';
import InvestigationWorkspace from './investigation/InvestigationWorkspace';

export default function HistoryWorkspace() {
  const [params] = useSearchParams();
  return params.get('view') === 'archive' ? <>
    <Link className="btn btn-secondary btn-sm" to="/history">Open investigation</Link>
    <JobHistoryPage />
  </> : <InvestigationWorkspace />;
}
