import matplotlib
matplotlib.use('Agg')

from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import pytest

_LEGACY_API_TESTS = {
    "test_api_cors.py", "test_api_jobs.py", "test_api_system.py", "test_device_selection.py",
    "test_m5_benchmark_and_scientific_validity.py", "test_m6_scientific_validation.py",
    "test_m8_live_monitoring.py",
}


@pytest.fixture(autouse=True)
def authenticated_api_regressions(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run existing protected-route regressions under a real isolated administrator session."""
    if request.path.name not in _LEGACY_API_TESTS:
        return
    from fastapi.testclient import TestClient
    from crowdflow_dna.api.jobs.manager import get_job_manager
    from crowdflow_dna.api.security import COOKIE, csrf_token, security_store

    monkeypatch.setenv("CROWDDNA_TRUSTED_HOSTS", "testserver")
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "m9-test-session" / "state.sqlite3"))
    monkeypatch.setenv("CROWDDNA_LIVE_NETWORKS", "127.0.0.1/32,192.0.2.0/24")
    request_original = TestClient.request
    websocket_original = TestClient.websocket_connect
    credentials = "integration-fixture-password"
    issued = None
    lock = Lock()

    def authorize(client, url):
        nonlocal issued
        with lock:
            if issued is None:
                store = security_store()
                store.create_user("fixture-admin", "admin", credentials, bootstrap=True)
                issued, identity = store.login("fixture-admin", credentials)
            else:
                identity = security_store().identity(issued)
            client.cookies.set(COOKIE, issued)
            if urlsplit(str(url)).path.startswith("/jobs"):
                factory = client.app.dependency_overrides.get(get_job_manager, get_job_manager)
                for job in factory().list_jobs(summary=True):
                    if not security_store().permits(identity, "job", job.job_id):
                        security_store().claim("job", job.job_id, "fixture-admin")
        return csrf_token(issued)

    def request_with_account(self, method, url, **kwargs):
        if method.upper() != "OPTIONS":
            csrf = authorize(self, url)
            kwargs["headers"] = {**(kwargs.get("headers") or {}), "X-CrowdDNA-CSRF": csrf}
        return request_original(self, method, url, **kwargs)

    def websocket_with_account(self, url, **kwargs):
        authorize(self, url)
        return websocket_original(self, url, **kwargs)

    monkeypatch.setattr(TestClient, "request", request_with_account)
    monkeypatch.setattr(TestClient, "websocket_connect", websocket_with_account)
