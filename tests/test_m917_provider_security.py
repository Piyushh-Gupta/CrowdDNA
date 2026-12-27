"""Adversarial security, SSRF, DNS rebinding, and delivery accounting tests for M9.17 provider."""

from __future__ import annotations

import json
import logging
import socket
from typing import Any

import httpx
import pytest

import crowdflow_dna.api.app  # noqa: F401
from crowdflow_dna.assistant import provider as provider_mod
from crowdflow_dna.assistant import retrieval as retrieval_mod
from crowdflow_dna.assistant.provider import (
    MAX_CONCURRENT_PROVIDER_REQUESTS,
    MAX_PROVIDER_RESPONSE_BYTES,
    PROVIDER_TIMEOUT_S,
    _PROVIDER_SEMAPHORE,
    _resolve_and_pin_host,
    get_provider_status,
    load_provider_config,
    synthesize_answer,
    validate_provider_url,
)
from crowdflow_dna.assistant.retrieval import EvidenceBundle
from crowdflow_dna.assistant.schemas import AssistantSection


def _sample_bundle() -> EvidenceBundle:
    return EvidenceBundle(
        evidence_status="grounded",
        answer_summary="Completed offline analysis shows 12 frames with peak occupancy 14.",
        sections=[
            AssistantSection(
                heading="Offline Job Telemetry",
                epistemic_tag="measured",
                content="Completed offline analysis shows 12 frames with peak occupancy 14.",
                bullets=["frames=12", "peak=14"],
            )
        ],
        citations=[],
        limitations=[],
        warnings=[],
        prompt_facts=["JOB job-1 frames=12 peak=14"],
        allowed_numbers={"1", "12", "14"},
        allow_llm_synthesis=True,
    )


def _dns_returning(*ips: str) -> Any:
    def _resolver(host: str, port: Any = None, **kwargs: Any) -> list[Any]:
        results: list[Any] = []
        for ip in ips:
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            results.append((family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port or 0)))
        return results

    return _resolver


def _set_remote_openai_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    base_url: str = "https://api.example.com/v1",
    api_key: str = "sk-super-secret-token-987654",
    allow_external: str = "1",
) -> None:
    monkeypatch.setenv("CROWDDNA_ASSISTANT_PROVIDER", "openai_compatible")
    monkeypatch.setenv("CROWDDNA_ASSISTANT_MODEL", "gpt-test")
    monkeypatch.setenv("CROWDDNA_ASSISTANT_BASE_URL", base_url)
    monkeypatch.setenv("CROWDDNA_ASSISTANT_API_KEY", api_key)
    monkeypatch.setenv("CROWDDNA_ASSISTANT_ALLOW_EXTERNAL", allow_external)


@pytest.mark.parametrize(
    "url,provider",
    [
        ("https://[::ffff:127.0.0.1]/v1", "openai_compatible"),
        ("http://[::ffff:127.0.0.1]:11434", "ollama"),
        ("https://[::ffff:169.254.169.254]/latest/meta-data", "openai_compatible"),
        ("https://[::ffff:10.0.0.1]/v1", "openai_compatible"),
        ("https://[::ffff:100.64.0.1]/v1", "openai_compatible"),
        ("https://100.64.0.1/v1", "openai_compatible"),
        ("https://100.127.255.254/v1", "openai_compatible"),
        ("https://[fc00::1]/v1", "openai_compatible"),
        ("https://[fd00:ec2::254]/v1", "openai_compatible"),
        ("https://[fec0::1]/v1", "openai_compatible"),
        ("https://[fe80::1]/v1", "openai_compatible"),
        ("https://0.0.0.0/v1", "openai_compatible"),
        ("https://[::]/v1", "openai_compatible"),
        ("https://224.0.0.1/v1", "openai_compatible"),
        ("https://[ff02::1]/v1", "openai_compatible"),
        ("https://127.0.0.1/v1", "anthropic"),
        ("https://[::1]/v1", "anthropic"),
        ("https://localhost/v1", "gemini"),
        ("https://sub.localhost/v1", "openai_compatible"),
        ("https://metadata.google.internal/v1", "openai_compatible"),
        ("https://secret-host.local/v1", "openai_compatible"),
    ],
)
def test_ssrf_blocks_ipv4_mapped_cgnat_ula_site_local_and_cloud_loopback(
    url: str,
    provider: str,
) -> None:
    """Reject IPv4-mapped IPv6, CGNAT, ULA, site-local, multicast, and cloud-provider loopback URLs."""
    ok, reason, is_loopback = validate_provider_url(url, provider=provider)
    assert ok is False
    assert reason
    assert is_loopback is False


def test_loopback_allowed_only_for_local_capable_providers() -> None:
    """Allow native loopback for Ollama and local OpenAI-compatible servers, never cloud providers."""
    assert validate_provider_url("http://127.0.0.1:11434", provider="ollama") == (True, None, True)
    assert validate_provider_url("http://[::1]:11434", provider="ollama") == (True, None, True)
    assert validate_provider_url("http://localhost:8000/v1", provider="openai_compatible") == (True, None, True)
    assert validate_provider_url("https://127.0.0.1/v1", provider="anthropic")[0] is False
    assert validate_provider_url("https://127.0.0.1/v1", provider="gemini")[0] is False


def test_dns_failure_and_empty_resolution_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail closed on DNS OSError, empty resolution, or any disallowed IP in multi-A responses."""
    def failing_dns(_host: str, _port: Any = None, **kwargs: Any) -> list[Any]:
        raise socket.gaierror("DNS failure")

    def empty_dns(_host: str, _port: Any = None, **kwargs: Any) -> list[Any]:
        return []

    ok_err, reason_err, _ = validate_provider_url(
        "https://api.example.com/v1",
        provider="openai_compatible",
        dns_resolver=failing_dns,
    )
    assert ok_err is False
    assert reason_err

    ok_empty, reason_empty, _ = validate_provider_url(
        "https://api.example.com/v1",
        provider="openai_compatible",
        dns_resolver=empty_dns,
    )
    assert ok_empty is False
    assert reason_empty

    # Mixed public + disallowed IP must reject the whole hostname
    ok_mixed, _, _ = validate_provider_url(
        "https://api.example.com/v1",
        provider="openai_compatible",
        dns_resolver=_dns_returning("93.184.216.34", "::ffff:127.0.0.1"),
    )
    assert ok_mixed is False

    ok_cgnat, _, _ = validate_provider_url(
        "https://api.example.com/v1",
        provider="openai_compatible",
        dns_resolver=_dns_returning("93.184.216.34", "100.64.1.10"),
    )
    assert ok_cgnat is False

    _set_remote_openai_env(monkeypatch)
    bundle = _sample_bundle()
    called = False

    def fail_transport(_req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    summary, used, warnings = synthesize_answer(
        "Summarize job",
        bundle,
        allow_external_provider=True,
        transport=httpx.MockTransport(fail_transport),
        dns_resolver=failing_dns,
    )
    assert called is False
    assert summary == bundle.answer_summary
    assert used.mode == "provider_error"
    assert used.delivery_status == "not_attempted"
    assert used.external_data_shared is False
    assert warnings


@pytest.mark.parametrize(
    "rebound_ips",
    [
        ("127.0.0.1",),
        ("169.254.169.254",),
        ("::ffff:127.0.0.1",),
        ("100.64.0.5",),
        ("fc00::1",),
        ("fec0::1",),
    ],
)
def test_dns_rebinding_between_config_and_dispatch_aborts_not_attempted(
    monkeypatch: pytest.MonkeyPatch,
    rebound_ips: tuple[str, ...],
) -> None:
    """Re-resolve DNS right before HTTP dispatch and abort with not_attempted if IP rebinds."""
    _set_remote_openai_env(monkeypatch)
    bundle = _sample_bundle()
    calls = 0

    def rebinding_resolver(host: str, port: Any = None, **kwargs: Any) -> list[Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _dns_returning("93.184.216.34")(host, port, **kwargs)
        return _dns_returning(*rebound_ips)(host, port, **kwargs)

    dispatched = False

    def fail_if_dispatched(_req: httpx.Request) -> httpx.Response:
        nonlocal dispatched
        dispatched = True
        return httpx.Response(200)

    summary, used, warnings = synthesize_answer(
        "Summarize job",
        bundle,
        allow_external_provider=True,
        transport=httpx.MockTransport(fail_if_dispatched),
        dns_resolver=rebinding_resolver,
    )
    assert calls >= 2
    assert dispatched is False
    assert summary == bundle.answer_summary
    assert used.mode == "provider_error"
    assert used.delivery_status == "not_attempted"
    assert used.external_data_shared is False
    assert "no data was transmitted" in used.disclosure.lower()
    assert warnings


def test_real_dispatch_pins_ip_sends_host_and_sni_and_ignores_proxy_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin TCP target to validated IP, set Host/SNI, enforce timeouts, and ignore HTTP(S)_PROXY."""
    _set_remote_openai_env(monkeypatch, base_url="https://api.example.com:8443/v1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:9999")

    captured: list[dict[str, Any]] = []
    orig_client_cls = httpx.Client

    class SpyClient(orig_client_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured.append({"client_kwargs": dict(kwargs)})
            super().__init__(*args, **kwargs)
            captured[-1]["mounts"] = dict(self._mounts)
            captured[-1]["follow_redirects"] = self.follow_redirects
            captured[-1]["trust_env"] = self.trust_env

    monkeypatch.setattr(provider_mod.httpx, "Client", SpyClient)

    def fake_handle_request(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "host_header": request.headers.get("Host"),
                "sni_hostname": request.extensions.get("sni_hostname"),
                "timeout": request.extensions.get("timeout"),
            }
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"answer_summary": "Peak is 14 across 12 frames."})}}]},
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fake_handle_request)

    summary, used, warnings = synthesize_answer(
        "Summarize job",
        _sample_bundle(),
        allow_external_provider=True,
        dns_resolver=_dns_returning("93.184.216.34"),
    )
    assert "Peak is 14" in summary
    assert used.mode == "external_llm"
    assert used.delivery_status == "transmission_confirmed"
    assert used.external_data_shared is True
    assert warnings == []

    client_info = captured[0]
    assert client_info["trust_env"] is False
    assert client_info["mounts"] == {}
    assert client_info["follow_redirects"] is False
    timeout = client_info["client_kwargs"]["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.connect == min(5.0, PROVIDER_TIMEOUT_S)
    assert timeout.read == PROVIDER_TIMEOUT_S

    req_info = captured[1]
    assert req_info["url"] == "https://93.184.216.34:8443/v1/chat/completions"
    assert req_info["host_header"] == "api.example.com:8443"
    assert req_info["sni_hostname"] == "api.example.com"


def test_ipv6_pinning_brackets_host_cleanly() -> None:
    """Pin IPv6 resolved targets with RFC 3986 brackets and preserve Host and SNI."""
    pinned = _resolve_and_pin_host(
        "https://api.example.com/v1/chat/completions",
        provider="openai_compatible",
        dns_resolver=_dns_returning("2606:2800:220:1:248:1893:25c8:1946"),
    )
    assert pinned.pinned_url == "https://[2606:2800:220:1:248:1893:25c8:1946]/v1/chat/completions"
    assert pinned.host_header == "api.example.com"
    assert pinned.sni_hostname == "api.example.com"


def test_redirect_302_never_followed_and_reports_transmission_attempted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject 3xx redirects without following and report transmission_attempted + external_data_shared=True."""
    _set_remote_openai_env(monkeypatch)
    bundle = _sample_bundle()
    requests_seen = 0

    def fake_handle_request(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        nonlocal requests_seen
        requests_seen += 1
        return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data"})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fake_handle_request)

    summary, used, warnings = synthesize_answer(
        "Summarize job",
        bundle,
        allow_external_provider=True,
        dns_resolver=_dns_returning("93.184.216.34"),
    )
    assert requests_seen == 1
    assert summary == bundle.answer_summary
    assert used.mode == "provider_error"
    assert used.delivery_status == "transmission_attempted"
    assert used.external_data_shared is True
    assert "transmitted" in used.disclosure.lower()
    assert any("redirect" in w.lower() and "transmitted" in w.lower() for w in warnings)


@pytest.mark.parametrize(
    "case_name,response_factory",
    [
        ("http_500", lambda _r: httpx.Response(500, json={"error": "upstream down"})),
        (
            "oversize_body",
            lambda _r: httpx.Response(200, content=b"x" * (MAX_PROVIDER_RESPONSE_BYTES + 1)),
        ),
        ("malformed_json", lambda _r: httpx.Response(200, content=b"{not-valid-json")),
        ("missing_fields", lambda _r: httpx.Response(200, json={"choices": []})),
        (
            "ungrounded_numbers",
            lambda _r: httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"answer_summary": "Count is 9999."})}}]},
            ),
        ),
    ],
)
def test_post_response_rejections_report_transmission_attempted(
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    response_factory: Any,
) -> None:
    """HTTP >= 400, oversize bodies, malformed JSON, missing fields, and ungrounded outputs report transmission_attempted."""
    _set_remote_openai_env(monkeypatch)
    bundle = _sample_bundle()

    summary, used, warnings = synthesize_answer(
        "Summarize job",
        bundle,
        allow_external_provider=True,
        transport=httpx.MockTransport(response_factory),
        dns_resolver=_dns_returning("93.184.216.34"),
    )
    assert summary == bundle.answer_summary, case_name
    assert used.mode == "provider_error"
    assert used.delivery_status == "transmission_attempted"
    assert used.external_data_shared is True
    assert "transmitted" in used.disclosure.lower()
    assert "no data" not in used.disclosure.lower()
    assert warnings and "transmitted" in warnings[0].lower()


def test_validate_provider_claims_hook_is_invoked_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invoke retrieval.validate_provider_claims when available and treat rejection as transmission_attempted."""
    _set_remote_openai_env(monkeypatch)
    bundle = _sample_bundle()
    hook_calls: list[str] = []

    def fake_validate(summary: str, _bundle: EvidenceBundle) -> tuple[bool, str | None]:
        hook_calls.append(summary)
        return False, "Claim failed grounding check."

    monkeypatch.setattr(retrieval_mod, "validate_provider_claims", fake_validate, raising=False)

    def ok_transport(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"answer_summary": "Peak 14 observed."})}}]},
        )

    summary, used, warnings = synthesize_answer(
        "Summarize job",
        bundle,
        allow_external_provider=True,
        transport=httpx.MockTransport(ok_transport),
        dns_resolver=_dns_returning("93.184.216.34"),
    )
    assert hook_calls == ["Peak 14 observed."]
    assert summary == bundle.answer_summary
    assert used.delivery_status == "transmission_attempted"
    assert used.external_data_shared is True
    assert any("grounding check" in w.lower() for w in warnings)


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda req: httpx.ReadTimeout("timed out", request=req),
        lambda req: httpx.ConnectTimeout("connect timeout", request=req),
        lambda req: httpx.ReadError("stream reset", request=req),
        lambda req: httpx.WriteError("broken pipe", request=req),
        lambda req: httpx.RemoteProtocolError("bad chunk", request=req),
    ],
)
def test_timeout_and_midflight_errors_report_unknown_delivery(
    monkeypatch: pytest.MonkeyPatch,
    exc_factory: Any,
) -> None:
    """Timeouts and mid-request transport/protocol errors report unknown_delivery and external_data_shared=True."""
    _set_remote_openai_env(monkeypatch)
    bundle = _sample_bundle()

    def raising_transport(req: httpx.Request) -> httpx.Response:
        raise exc_factory(req)

    summary, used, warnings = synthesize_answer(
        "Summarize job",
        bundle,
        allow_external_provider=True,
        transport=httpx.MockTransport(raising_transport),
        dns_resolver=_dns_returning("93.184.216.34"),
    )
    assert summary == bundle.answer_summary
    assert used.mode == "provider_error"
    assert used.delivery_status == "unknown_delivery"
    assert used.external_data_shared is True
    assert "unknown_delivery" in used.disclosure
    assert any("unknown_delivery" in w for w in warnings)


def test_loopback_ollama_delivery_statuses_keep_external_data_shared_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loopback Ollama reports accurate delivery_status while keeping external_data_shared=False."""
    monkeypatch.setenv("CROWDDNA_ASSISTANT_PROVIDER", "ollama")
    monkeypatch.setenv("CROWDDNA_ASSISTANT_MODEL", "llama3.2:latest")
    monkeypatch.setenv("CROWDDNA_ASSISTANT_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("CROWDDNA_ASSISTANT_ALLOW_EXTERNAL", "0")
    bundle = _sample_bundle()

    _, ok_used, _ = synthesize_answer(
        "Summarize job",
        bundle,
        allow_external_provider=False,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"message": {"content": json.dumps({"answer_summary": "Peak 14."})}})
        ),
    )
    assert ok_used.delivery_status == "transmission_confirmed"
    assert ok_used.external_data_shared is False

    _, err_used, _ = synthesize_answer(
        "Summarize job",
        bundle,
        allow_external_provider=False,
        transport=httpx.MockTransport(lambda _r: httpx.Response(500)),
    )
    assert err_used.delivery_status == "transmission_attempted"
    assert err_used.external_data_shared is False


def test_bounded_concurrency_semaphore_saturation_returns_not_attempted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saturating the provider semaphore fails fast with not_attempted and external_data_shared=False."""
    _set_remote_openai_env(monkeypatch)
    bundle = _sample_bundle()
    acquired = 0
    try:
        for _ in range(MAX_CONCURRENT_PROVIDER_REQUESTS):
            assert _PROVIDER_SEMAPHORE.acquire(blocking=False) is True
            acquired += 1

        called = False

        def fail_if_called(_req: httpx.Request) -> httpx.Response:
            nonlocal called
            called = True
            return httpx.Response(200)

        summary, used, warnings = synthesize_answer(
            "Summarize job",
            bundle,
            allow_external_provider=True,
            transport=httpx.MockTransport(fail_if_called),
            dns_resolver=_dns_returning("93.184.216.34"),
        )
        assert called is False
        assert summary == bundle.answer_summary
        assert used.mode == "provider_error"
        assert used.delivery_status == "not_attempted"
        assert used.external_data_shared is False
        assert any("concurrency" in w.lower() for w in warnings)
    finally:
        for _ in range(acquired):
            _PROVIDER_SEMAPHORE.release()

    # After release, a subsequent call succeeds cleanly
    summary_after, used_after, _ = synthesize_answer(
        "Summarize job",
        bundle,
        allow_external_provider=True,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"answer_summary": "Peak 14."})}}]},
            )
        ),
        dns_resolver=_dns_returning("93.184.216.34"),
    )
    assert summary_after == "Peak 14."
    assert used_after.delivery_status == "transmission_confirmed"


def test_secrets_and_raw_endpoints_scrubbed_from_errors_warnings_disclosures_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """API keys, URL credentials, and raw endpoints must never leak into errors, warnings, disclosures, or logs."""
    secret_key = "sk-super-secret-leak-test-987654"
    _set_remote_openai_env(
        monkeypatch,
        base_url="https://api.example.com/v1",
        api_key=secret_key,
    )
    bundle = _sample_bundle()

    with caplog.at_level(logging.DEBUG, logger="crowdflow_dna.assistant.provider"):
        # 1) Transport exception embedding secret and raw URL
        def leaky_transport(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(
                f"Connect failed for https://user:pw@api.example.com/v1/chat/completions Bearer {secret_key}",
                request=req,
            )

        _, used_err, warn_err = synthesize_answer(
            "Summarize job",
            bundle,
            allow_external_provider=True,
            transport=httpx.MockTransport(leaky_transport),
            dns_resolver=_dns_returning("93.184.216.34"),
        )
        assert secret_key not in used_err.disclosure
        assert "user:pw" not in used_err.disclosure
        assert "api.example.com" not in used_err.disclosure
        for w in warn_err:
            assert secret_key not in w
            assert "user:pw" not in w
            assert "api.example.com" not in w

        # 2) Response payload echoing the API key
        def echoing_transport(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({"answer_summary": f"Peak 14 with key {secret_key}."})
                            }
                        }
                    ]
                },
            )

        summary_echo, _, _ = synthesize_answer(
            "Summarize job",
            bundle,
            allow_external_provider=True,
            transport=httpx.MockTransport(echoing_transport),
            dns_resolver=_dns_returning("93.184.216.34"),
        )
        assert secret_key not in summary_echo
        assert "[redacted]" in summary_echo

        # 3) Status check on invalid credentialed URL
        monkeypatch.setenv("CROWDDNA_ASSISTANT_BASE_URL", "https://user:pw@api.example.com/v1")
        cfg = load_provider_config(dns_resolver=_dns_returning("93.184.216.34"))
        status = get_provider_status(cfg)
        assert status.configured is False
        assert secret_key not in status.disclosure
        assert "user:pw" not in status.disclosure
        assert "api.example.com" not in status.disclosure

    assert secret_key not in caplog.text
    assert "user:pw" not in caplog.text
    assert "api.example.com" not in caplog.text
