"""Exercise the paid start path without credentials, network, or a real ledger."""
import json
from unittest.mock import Mock

import pytest
import requests

from scripts import vast_ai_manager as vast

INSTANCE = {
    "id": 123, "label": vast.DEFAULT_LABEL, "actual_status": "running",
    "public_ipaddr": "192.0.2.1", "ports": {"6006/tcp": [{"HostPort": "12345"}]},
}
OFFER = {
    "id": 45, "gpu_name": "RTX 3090 Ti", "num_gpus": 1, "gpu_ram": 24576,
    "verification": "verified", "direct_port_count": 1, "disk_space": 90,
    "geolocation": "Tokyo, JP", "dph_total": 0.35, "machine_id": 91,
}


def response(body):
    return Mock(status_code=200, json=Mock(return_value=body))


@pytest.fixture
def start(monkeypatch, tmp_path):
    monkeypatch.setenv("VAST_API_KEY", "test")
    monkeypatch.setattr(requests.sessions.Session, "request", Mock(side_effect=AssertionError("network")))
    monkeypatch.setattr(vast, "list_instances", Mock(return_value=[]))
    monkeypatch.setattr(vast, "get_instance", Mock(return_value=INSTANCE))
    monkeypatch.setattr(vast, "create_instance", Mock(return_value={"new_contract": 123}))
    monkeypatch.setattr(vast, "instance_logs", Mock(return_value="GPU runtime check passed"))
    monkeypatch.setattr(requests, "post", Mock(return_value=response({"offers": [OFFER]})))
    monkeypatch.setattr(requests, "get", Mock(return_value=response({"ok": True})))
    ledger = tmp_path / "known.json"
    return lambda *args: vast.main(["start", "--image", "test", "--known-good-file", str(ledger), *args])


def test_reuse_verifies_both_checks_without_resolving_image(start, tmp_path):
    vast.list_instances.return_value = [INSTANCE]
    assert start("--image", "") == 0
    requests.get.assert_called_once_with("http://192.0.2.1:12345/health", timeout=10, allow_redirects=False)
    vast.instance_logs.assert_called_once_with("test", 123)
    requests.post.assert_not_called()
    vast.create_instance.assert_not_called()
    assert not (tmp_path / "known.json").exists()


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("failure", ["health", "missing", "stale", "logs", "label", "port"])
def test_failure_never_reports_ready_or_retries_creation(start, tmp_path, capsys, monkeypatch, reuse, failure):
    if reuse:
        vast.list_instances.return_value = [INSTANCE]
    if failure == "health":
        requests.get.return_value = response({"ok": False})
    elif failure == "missing":
        vast.instance_logs.return_value = "starting"
    elif failure == "stale":
        vast.instance_logs.return_value += "\nGPU runtime check failed:"
    elif failure == "logs":
        vast.instance_logs.side_effect = requests.Timeout("signed-url")
    elif failure == "label":
        vast.get_instance.return_value = dict(INSTANCE, label="unrelated")
    else:
        vast.get_instance.return_value = dict(INSTANCE, ports={})
    monkeypatch.setattr(vast, "time", Mock(monotonic=Mock(side_effect=range(10))))
    with pytest.raises(SystemExit):
        start("--health-timeout", "2", "--timeout", "2")
    out, err = capsys.readouterr()
    assert "Instance ready" not in out and "123" in err and "signed-url" not in err
    assert not (tmp_path / "known.json").exists()
    assert vast.create_instance.call_count == int(not reuse)


def test_offer_filters_apply_before_model_selection_and_use_requested_disk(start, tmp_path):
    invalid = [dict(OFFER, **change) for change in (
        {"direct_port_count": None}, {"direct_port_count": 0}, {"disk_space": 79},
        {"dph_total": 0.36}, {"dph_total": None}, {"num_gpus": 2}, {"gpu_ram": 11999},
        {"country_code": "cn "}, {"verification": "unverified"}, {"rentable": False}, {"rented": True},
    )]
    second = dict(OFFER, gpu_name="RTX 3090", id=46)
    requests.post.side_effect = [response({"offers": invalid}), response({"offers": [second]})]
    assert start("--disk", "80") == 0
    assert requests.post.call_count == 2
    query = requests.post.call_args.kwargs["json"]
    assert query["allocated_storage"] == query["disk_space"]["gte"] == 80
    assert query["direct_port_count"]["gte"] == 1
    assert query["dph_total"]["lte"] == 0.35
    assert vast.create_instance.call_args.args[1] == 46
    entry, = json.loads((tmp_path / "known.json").read_text())["instances"]
    assert (entry["machine_id"], entry["country_code"]) == (91, "JP")


@pytest.mark.parametrize("price", ["-1", "nan", "inf"])
def test_invalid_cap_cannot_disable_limit(start, price):
    with pytest.raises(SystemExit):
        start("--max-price", price)
    requests.post.assert_not_called()


def test_zero_is_explicit_opt_out(start):
    requests.post.return_value = response({"offers": [dict(OFFER, dph_total=1.5)]})
    assert start("--max-price", "0") == 0
    assert "dph_total" not in requests.post.call_args.kwargs["json"]


@pytest.mark.parametrize("result", [requests.HTTPError(response=Mock(status_code=503)), requests.Timeout(), {}])
def test_uncertain_create_is_never_retried(start, result, capsys):
    requests.post.return_value = response({"offers": [OFFER, dict(OFFER, id=47)]})
    vast.create_instance.side_effect = [result]
    with pytest.raises(SystemExit):
        start()
    assert "Check status" in capsys.readouterr().err
    assert vast.create_instance.call_count == 1


def test_only_linux_amd64_digest_is_used(start):
    images = [{"os": "linux", "architecture": "arm64", "digest": "arm"}]
    requests.get.return_value = response({"digest": "index", "images": images})
    with pytest.raises(SystemExit):
        vast.latest_digest()
    images.append({"os": "linux", "architecture": "amd64", "digest": "x86"})
    assert vast.latest_digest() == "x86"


def test_definite_rejection_can_try_next_offer(start):
    requests.post.return_value = response({"offers": [OFFER, dict(OFFER, id=47)]})
    vast.create_instance.side_effect = [requests.HTTPError(response=Mock(status_code=409)), {"new_contract": 123}]
    assert start() == 0
    assert [call.args[1] for call in vast.create_instance.call_args_list] == [45, 47]


def test_log_download_error_does_not_expose_signed_url(monkeypatch):
    url = "https://example.invalid/logs?token=private"
    monkeypatch.setattr(requests, "put", Mock(return_value=response({"result_url": url})))
    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.Timeout(url)))
    monkeypatch.setattr(vast, "time", Mock(monotonic=Mock(side_effect=[0, 1, 31])))
    with pytest.raises(RuntimeError) as exc:
        vast.instance_logs("test", 123)
    assert url not in str(exc.value) and "private" not in str(exc.value)
