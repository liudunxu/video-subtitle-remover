#!/usr/bin/env python3
"""Reusable Vast.ai manager for the video-subtitle-remover API deployment.

Reads the API key from the VAST_API_KEY environment variable.
"""

import argparse
import datetime
import json
import math
import os
import re
import sys
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Set

import requests

BASE_URL = "https://console.vast.ai/api/v0"
BASE_URL_V1 = "https://console.vast.ai/api/v1"
DOCKER_REPO = "liudunxu/video-subtitle-remover"
DOCKER_TAG = "vast-gpu"
LABEL_PREFIX = "video-subtitle-remover-api-"
DEFAULT_LABEL = "video-subtitle-remover-api-mvp"
DEFAULT_PORT = 6006
DEFAULT_DISK = 70
DEFAULT_GPU = "RTX 3090"
# GPU 型号偏好顺序（对齐 OmniVoice 的逐级降级模式）：未显式 --gpu 时
# 按此顺序搜索，当前型号没有可用单卡 offer 才降级到下一个。
GPU_PREFERENCE = ["RTX 3090 Ti", "RTX 3090", "RTX 4090"]
DEFAULT_MIN_VRAM_MB = 12000
# 单价上限（$/hr，对齐 OmniVoice 的 dph_total 硬过滤）。超过上限的 offer 不进候选池，
# 因此"没有便宜机器"会报错而不是悄悄加价；确实无货时用 --max-price 0 关闭上限。
DEFAULT_MAX_PRICE = 0.35
KNOWN_GOOD_FILE = os.path.join(os.path.dirname(__file__), "vast_known_good.json")

# Preferred CPU families for the current image stack (PyTorch 2.8 + PaddlePaddle 3.0).
# These CPUs are known to support AVX2/FMA and avoid the Illegal instruction crashes
# seen on very old Intel Xeon E5 v2/v3 and generic Common KVM processor labels.
# Matched against _normalize_cpu_name() output (lowercase, ®/™ stripped), so entries
# must be lowercase and must not contain trademark glyphs.
_PREFERRED_CPU_SUBSTRINGS = [
    "amd ryzen",
    "amd epyc 7",
    "amd epyc 8",
    "amd epyc 9",
    # Xeon E5 v4 == Broadwell-EP, the whole family has AVX2/FMA; listing single
    # models here used to miss the majority of real offers (E5-2680 v4 etc).
    " v4",
    "xeon w-",
    "xeon gold",
    "xeon silver",
    "xeon platinum",
    # Xeon 6xxx (Granite Rapids / Sierra Forest)
    "xeon 6",
    "core i5-",
    "core i7-",
    "core i9-",
    "core ultra",
]

# Region priority for video-subtitle-remover-api deployments (aligned with
# OmniVoice): Southeast Asia first, then East Asia (KR/TW/JP/HK), then other
# Asia, then Americas. A previous Oman (West Asia) pick downloaded at ~6KB/s.
_SOUTHEAST_ASIA_COUNTRY_CODES = {"SG", "TH", "VN", "MY", "ID", "PH", "KH", "MM", "LA", "BN", "TL"}
_EAST_ASIA_COUNTRY_CODES = {"KR", "TW", "JP", "HK", "MO"}
_OTHER_ASIA_COUNTRY_CODES = {"IN", "TR", "AE", "SA", "IL", "QA", "KW", "BH", "OM"}
_AMERICAS_COUNTRY_CODES = {"US", "CA", "MX", "BR", "AR", "CL", "CO", "PE"}

# 国家黑名单：这些地区的 offer 一律不选（对齐 OmniVoice 的 never-CN 规则；
# 拉镜像慢/不稳定曾是中国区机器的常态）。
_OFFER_COUNTRY_BLACKLIST = {"CN"}

REQUIRED_ENV = {
    f"-p {DEFAULT_PORT}:{DEFAULT_PORT}": "1",
    "HOST": "0.0.0.0",
    "PORT": str(DEFAULT_PORT),
    "VSR_REQUIRE_GPU": "1",
    "VSR_API_WORK_DIR": "/workspace/video_subtitle_remover_api",
    "XDG_CACHE_HOME": "/workspace/.cache",
    "MPLCONFIGDIR": "/workspace/.cache/matplotlib",
    "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
}


def _api_key() -> str:
    key = os.environ.get("VAST_API_KEY")
    if not key:
        raise SystemExit("Error: VAST_API_KEY environment variable is required.")
    return key


def _headers(key: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _die(msg: str) -> None:
    print(msg, file=sys.stderr)
    raise SystemExit(1)


def latest_digest() -> str:
    """Resolve the current linux/amd64 digest for the configured Docker tag."""
    url = f"https://hub.docker.com/v2/repositories/{DOCKER_REPO}/tags/{DOCKER_TAG}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    for img in data.get("images") or []:
        if img.get("os") == "linux" and img.get("architecture") == "amd64" and img.get("digest"):
            return img["digest"]
    _die("Could not resolve linux/amd64 image digest from Docker Hub.")


def list_instances(key: str, cols: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """List every visible instance, failing closed if a page cannot be read."""
    params = {
        "select_cols": json.dumps(cols or [
            "id", "label", "actual_status", "cur_state", "status_msg", "ports", "public_ipaddr",
        ]),
        "order_by": json.dumps([{"col": "id", "dir": "asc"}]),
        "limit": 50,
    }
    instances: List[Dict[str, Any]] = []
    seen_tokens: Set[str] = set()
    while True:
        resp = requests.get(
            f"{BASE_URL_V1}/instances/", headers=_headers(key), params=params.copy(), timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        if (
            not isinstance(data, dict)
            or data.get("success") is not True
            or not isinstance(data.get("instances"), list)
            or "next_token" not in data
        ):
            raise RuntimeError("Invalid Vast instance list response; refusing to use an incomplete list.")
        instances.extend(data["instances"])
        token = data["next_token"]
        if token is None or token == "":
            return instances
        if not isinstance(token, str) or token in seen_tokens:
            raise RuntimeError("Invalid or repeated Vast instance page token; refusing to use an incomplete list.")
        seen_tokens.add(token)
        params["after_token"] = token


def is_project_label(label: Any) -> bool:
    return isinstance(label, str) and label.startswith(LABEL_PREFIX)


def require_project_label(label: str) -> None:
    if not is_project_label(label):
        raise ValueError(f"Instance label must start with '{LABEL_PREFIX}'.")


def matching_instances(instances: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [i for i in instances if is_project_label(i.get("label"))]


def destroy_instance(key: str, instance_id: int) -> Dict[str, Any]:
    # Labels can change after the initial list; check again before deleting.
    current = get_instance(key, instance_id)
    if (
        current is None
        or str(current.get("id")) != str(instance_id)
        or not is_project_label(current.get("label"))
    ):
        raise ValueError(
            f"Instance {instance_id} is missing or no longer has the project label; refusing to delete it."
        )
    resp = requests.delete(
        f"{BASE_URL}/instances/{instance_id}/", headers=_headers(key), timeout=60
    )
    resp.raise_for_status()
    return resp.json()


def search_offers(
    key: str,
    gpu_name: str = DEFAULT_GPU,
    min_vram_mb: int = DEFAULT_MIN_VRAM_MB,
    max_price: float = DEFAULT_MAX_PRICE,
    limit: int = 200,
    disk: int = DEFAULT_DISK,
) -> List[Dict[str, Any]]:
    payload: Dict[str, Any] = {
        "gpu_name": {"in": [gpu_name]},
        # 只选单卡机：本服务只用一张 GPU，多卡整机属于白花钱
        # （此前是 {"gte": 1}，曾因此选中一台 4x3090）。
        "num_gpus": {"eq": 1},
        "gpu_ram": {"gte": min_vram_mb},
        "disk_space": {"gte": disk},
        "allocated_storage": disk,
        "direct_port_count": {"gte": 1},
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "type": "ondemand",
        "limit": limit,
    }
    # 单价上限在服务端过滤：vast 返回的 offer 不按价格排序，limit 截断可能把
    # 便宜机器挡在外面，所以先让服务端按价格筛，再在结果里排序。
    if max_price > 0:
        payload["dph_total"] = {"lte": max_price}
    resp = requests.post(
        f"{BASE_URL}/bundles/", headers=_headers(key), json=payload, timeout=60
    )
    resp.raise_for_status()
    data = resp.json()
    offers = data.get("offers", []) or []
    # Check the actual quote before choosing a GPU tier or spending money.
    eligible = []
    for offer in offers:
        price = offer.get("dph_total")
        if (
            offer.get("gpu_name") == gpu_name
            and offer.get("num_gpus") == 1
            and (offer.get("gpu_ram") or 0) >= min_vram_mb
            and (offer.get("direct_port_count") or 0) >= 1
            and (offer.get("disk_space") or 0) >= disk
            and offer.get("verified", offer.get("verification") == "verified") is True
            and offer.get("rentable", True) is True
            and not offer.get("rented")
            and _offer_country(offer) not in _OFFER_COUNTRY_BLACKLIST
            and isinstance(price, (int, float)) and math.isfinite(price) and price >= 0
            and (max_price == 0 or price <= max_price)
        ):
            eligible.append(offer)
    return eligible


def create_instance(
    key: str,
    offer_id: int,
    image: str,
    label: str = DEFAULT_LABEL,
    disk: int = DEFAULT_DISK,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    require_project_label(label)
    body: Dict[str, Any] = {
        "image": image,
        "label": label,
        "disk": disk,
        "runtype": "args",
        "target_state": "running",
        "env": env or {},
    }
    resp = requests.put(
        f"{BASE_URL}/asks/{offer_id}/", headers=_headers(key), json=body, timeout=60
    )
    resp.raise_for_status()
    return resp.json()


def get_instance(key: str, instance_id: int) -> Optional[Dict[str, Any]]:
    """Fetch a single instance via the v1 endpoint using select_filters."""
    filters = urllib.parse.quote(json.dumps({"id": {"eq": instance_id}}))
    cols = urllib.parse.quote(json.dumps([
        "id", "label", "actual_status", "cur_state", "status_msg", "ports",
        "public_ipaddr", "dph_total", "gpu_name", "disk_usage"
    ]))
    url = f"{BASE_URL_V1}/instances/?select_filters={filters}&select_cols={cols}&limit=5"
    resp = requests.get(url, headers=_headers(key), timeout=60)
    resp.raise_for_status()
    data = resp.json()
    if (
        not isinstance(data, dict)
        or data.get("success") is not True
        or not isinstance(data.get("instances"), list)
    ):
        raise RuntimeError("Invalid Vast instance lookup response.")
    return next((i for i in data["instances"] if str(i.get("id")) == str(instance_id)), None)


def instance_logs(key: str, instance_id: int, tail: str = "800") -> str:
    """Request instance logs and fetch them from the returned S3 URL.

    Vast.ai logs are async: the PUT returns a result_url that must be
    polled briefly before it becomes available.
    """
    resp = requests.put(
        f"{BASE_URL}/instances/request_logs/{instance_id}",
        headers=_headers(key),
        json={"tail": tail},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    result_url = data.get("result_url")
    if not result_url:
        raise RuntimeError("No log URL in Vast response.")

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            log_resp = requests.get(result_url, timeout=30)
            log_resp.raise_for_status()
            return log_resp.text
        except requests.RequestException:
            time.sleep(2)
    raise RuntimeError("Could not retrieve instance logs.")


def _public_url(instance: Dict[str, Any]) -> Optional[str]:
    ports = instance.get("ports", {}) or {}
    public_ip = instance.get("public_ipaddr") or instance.get("public_ip")
    if not public_ip:
        return None

    # Vast.ai exposes ports as {"6006/tcp": [{"HostIp": "...", "HostPort": "..."}]}
    for key, mappings in ports.items():
        if key in (f"{DEFAULT_PORT}/tcp", str(DEFAULT_PORT)):
            if isinstance(mappings, list) and mappings:
                host_port = mappings[0].get("HostPort")
                if host_port:
                    return f"http://{public_ip}:{host_port}"
    return None


def load_known_good(path: str = KNOWN_GOOD_FILE) -> List[Dict[str, Any]]:
    """Load the known-good instance ledger from JSON."""
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("instances", []) or []
    except (json.JSONDecodeError, OSError) as e:
        print(f"Warning: could not read known-good file {path}: {e}", file=sys.stderr)
        return []


def save_known_good(instances: List[Dict[str, Any]], path: str = KNOWN_GOOD_FILE) -> None:
    """Persist the known-good instance ledger to JSON."""
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"instances": instances}, f, indent=2, ensure_ascii=False)
        print(f"Updated known-good instances in {path}")
    except OSError as e:
        print(f"Warning: could not write known-good file {path}: {e}", file=sys.stderr)


def _build_known_good_entry(instance_id: int, offer: Dict[str, Any], image: str) -> Dict[str, Any]:
    """Build a ledger entry for a successfully started instance."""
    return {
        "instance_id": instance_id,
        "machine_id": offer.get("machine_id"),
        "gpu_name": offer.get("gpu_name"),
        "cpu_name": offer.get("cpu_name"),
        "country_code": _offer_country(offer),
        "region": _offer_region(offer),
        "image": image,
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "notes": "GPU runtime check passed",
    }


def _offer_country(offer: Dict[str, Any]) -> str:
    country = (offer.get("country_code") or "").strip().upper()
    if not country:
        # vast 的 geolocation 形如 "City, CC"，取逗号后的国家码精确匹配，
        # 避免子串误伤（如 "in" 命中 "Singapore"）。
        geo = (offer.get("geolocation") or "")
        country = geo.rsplit(",", 1)[-1].strip().upper() if geo else ""
    return country


def _offer_region(offer: Dict[str, Any]) -> str:
    country = _offer_country(offer)
    if country in _SOUTHEAST_ASIA_COUNTRY_CODES:
        return "southeast_asia"
    if country in _EAST_ASIA_COUNTRY_CODES:
        return "east_asia"
    if country in _OTHER_ASIA_COUNTRY_CODES:
        return "other_asia"
    if country in _AMERICAS_COUNTRY_CODES:
        return "americas"
    return "other"


def _normalize_cpu_name(offer: Dict[str, Any]) -> str:
    """Lowercase a Vast `cpu_name` and drop ®/™ so whitelist substrings match.

    Vast reports e.g. "Xeon® E5-2680 v4 " and "Core™ i7-9700F "; without this
    normalization none of the Intel entries in _PREFERRED_CPU_SUBSTRINGS ever
    matched, so ~46% of live offers were scored as "unrecognized CPU".
    """
    cpu = str(offer.get("cpu_name") or "")
    cpu = cpu.replace("®", " ").replace("™", " ")
    return re.sub(r"\s+", " ", cpu).strip().lower()


def _cpu_score(offer: Dict[str, Any]) -> int:
    """Prefer known-good modern CPUs; penalise generic/unknown/old CPUs."""
    cpu = _normalize_cpu_name(offer)
    if not cpu or cpu == "common kvm processor":
        return 100
    if any(sub in cpu for sub in _PREFERRED_CPU_SUBSTRINGS):
        return 0
    return 50


def _score_offer(offer: Dict[str, Any], known_good_machine_ids: Optional[Set[int]] = None) -> tuple:
    # Prefer known-good machines, then SEA > East Asia > other Asia > Americas,
    # then known-good CPUs, then lower price, then reliability; fewer CPU cores
    # as the final tie-break (同等条件下少核机器，少占资源碎片).
    # 价格必须排在 reliability 之前：reliability 是连续浮点数，几乎不会相等，
    # 放在价格前面等于让价格永远不参与决策（曾因此选中贵 4% 的机器）。
    machine_id = offer.get("machine_id")
    is_known_good = bool(known_good_machine_ids and machine_id in known_good_machine_ids)
    region_rank = {
        "southeast_asia": 0,
        "east_asia": 1,
        "other_asia": 2,
        "americas": 3,
        "other": 4,
    }.get(_offer_region(offer), 4)
    cpu_rank = _cpu_score(offer)
    reliability = offer.get("reliability", 0) or 0
    dph = offer.get("dph_total", float("inf")) or float("inf")
    cpu_cores = offer.get("cpu_cores_effective") or offer.get("cpu_cores") or 0
    return (0 if is_known_good else 1, region_rank, cpu_rank, dph, -reliability, cpu_cores)


def cmd_status(key: str, args: argparse.Namespace) -> int:
    instances = list_instances(key)
    matches = matching_instances(instances)
    if not matches:
        print(f"No instances with label prefix '{LABEL_PREFIX}' found.")
        return 0

    print(f"{'ID':>8}  {'Label':<36}  {'Status':<12}  {'Public URL'}")
    for i in matches:
        iid = i.get("id") or "?"
        url = _public_url(i) or "-"
        print(
            f"{iid:>8}  "
            f"{i.get('label', ''):<36}  "
            f"{i.get('actual_status', '?'):<12}  "
            f"{url}"
        )
    return 0


def cmd_stop(key: str, args: argparse.Namespace) -> int:
    instances = list_instances(key)
    matches = matching_instances(instances)
    if not matches:
        print(f"No instances with label prefix '{LABEL_PREFIX}' to delete.")
        return 0

    print(f"Deleting {len(matches)} matching instance(s)...")
    failed = False
    for i in matches:
        iid = i["id"]
        label = i.get("label", "")
        status = i.get("actual_status", "?")
        print(f"  Deleting {iid} ({label}, status={status}) ...")
        try:
            destroy_instance(key, iid)
            print(f"  Deleted {iid}.")
        except (requests.RequestException, ValueError, RuntimeError) as e:
            failed = True
            print(f"  Failed to delete {iid}: {e}", file=sys.stderr)

    # Verify
    remaining = matching_instances(list_instances(key))
    if remaining:
        print("WARNING: Some matching instances remain:", file=sys.stderr)
        for i in remaining:
            print(f"  {i['id']} {i.get('label')}", file=sys.stderr)
        return 1
    if failed:
        print("WARNING: Some instances were not deleted; see errors above.", file=sys.stderr)
        return 1
    print("All matching instances deleted.")
    return 0


def _health_ok(url: str) -> bool:
    try:
        resp = requests.get(f"{url}/health", timeout=10, allow_redirects=False)
        print(f"  /health status={resp.status_code}")
        if resp.status_code != 200:
            return False
        body = resp.json()
        return isinstance(body, dict) and body.get("ok") is True
    except (requests.RequestException, ValueError):
        return False


def _verify_instance(key: str, instance_id: int, args: argparse.Namespace) -> None:
    def fail(reason):
        _die(f"Instance {instance_id}: {reason}. It may still incur charges. Check status before retrying.")

    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        try:
            instance = get_instance(key, instance_id)
        except (requests.RequestException, ValueError, RuntimeError):
            fail("could not verify instance status")
        if instance:
            if str(instance.get("id")) != str(instance_id) or not is_project_label(instance.get("label")):
                fail("instance ID or project label changed")
            url = _public_url(instance)
            if instance.get("actual_status") == "running" and url:
                break
        time.sleep(args.interval)
    else:
        fail("timed out waiting for running and port mapping")

    deadline = time.monotonic() + args.health_timeout
    while time.monotonic() < deadline:
        if _health_ok(url):
            break
        time.sleep(args.interval)
    else:
        fail("health check timed out")

    try:
        logs = instance_logs(key, instance_id)
    except (requests.RequestException, ValueError, RuntimeError):
        fail("could not verify GPU logs")
    if args.show_logs:
        print(logs[-4000:])
    if logs.rfind("GPU runtime check passed") <= logs.rfind("GPU runtime check failed"):
        fail("no successful GPU runtime check in recent logs")
    print(f"Instance ready: {instance_id} (GPU runtime check passed)")
    print(f"Public URL: {url}")


def cmd_start(key: str, args: argparse.Namespace, *, service_api_key: Optional[str] = None) -> int:
    try:
        require_project_label(args.label)
    except ValueError as e:
        _die(f"Error: {e}")
    if not math.isfinite(args.max_price) or args.max_price < 0:
        _die("--max-price must be finite and non-negative.")
    if args.disk <= 0 or args.min_vram_mb < DEFAULT_MIN_VRAM_MB:
        _die(f"Require positive disk and at least {DEFAULT_MIN_VRAM_MB} MB VRAM.")
    if min(args.timeout, args.health_timeout, args.interval) <= 0:
        _die("Timeouts and polling interval must be positive.")

    for instance in matching_instances(list_instances(key)):
        if instance.get("actual_status") == "running":
            print(f"Verifying existing instance {instance['id']} for reuse.")
            _verify_instance(key, instance["id"], args)
            return 0

    image = args.image
    if not image:
        digest = latest_digest()
        image = f"{DOCKER_REPO}@{digest}"
        print(f"Resolved latest image: {image}")

    known_good = load_known_good(args.known_good_file)
    known_good_machine_ids = {i.get("machine_id") for i in known_good if i.get("machine_id")}
    if known_good_machine_ids:
        print(
            f"Loaded {len(known_good)} known-good instance(s); "
            f"preferring machine_ids: {sorted(known_good_machine_ids)}"
        )

    # GPU 型号偏好（未显式 --gpu 时按 GPU_PREFERENCE 顺序逐级降级）
    gpu_candidates = [args.gpu] if args.gpu else GPU_PREFERENCE
    cap = f"<= ${args.max_price}/hr" if args.max_price > 0 else "no price cap"
    offers = []
    for gpu_name in gpu_candidates:
        print(
            f"Searching on-demand single-GPU offers for {gpu_name} with "
            f">= {args.min_vram_mb} MB VRAM, {cap} ..."
        )
        offers = search_offers(
            key,
            gpu_name=gpu_name,
            min_vram_mb=args.min_vram_mb,
            max_price=args.max_price,
            disk=args.disk,
        )
        if offers:
            break
        print(f"  No {gpu_name} offers within {cap}; falling back to next GPU model.")
    if not offers:
        _die(
            f"No suitable offers found ({cap}). Raise --max-price, or pass "
            "--max-price 0 to disable the cap."
        )

    offers.sort(key=lambda o: _score_offer(o, known_good_machine_ids))

    # Only a definite rejection is safe to retry with another offer.
    for offer in offers[:5]:
        offer_id = offer.get("id")
        region = _offer_region(offer)
        cpu = offer.get("cpu_name", "unknown")
        print(
            f"Trying offer {offer_id} ({region}, cpu={cpu}, "
            f"reliability={offer.get('reliability')}, "
            f"dph=${offer.get('dph_total')}) ..."
        )
        try:
            result = create_instance(
                key,
                offer_id,
                image,
                label=args.label,
                disk=args.disk,
                env={**REQUIRED_ENV, "VSR_API_KEY": service_api_key} if service_api_key else REQUIRED_ENV,
            )
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in (400, 404, 409, 410, 422):
                print(f"  Offer {offer_id} rejected (HTTP {status}).", file=sys.stderr)
                continue
            _die(f"Creation uncertain for offer {offer_id}. Check status before retrying.")
        except (requests.RequestException, ValueError):
            _die(f"Creation uncertain for offer {offer_id}. Check status before retrying.")
        created_id = result.get("new_contract") if isinstance(result, dict) else None
        if not created_id:
            _die(f"Creation uncertain for offer {offer_id}. Check status before retrying.")

        print(f"Created instance {created_id} from offer {offer_id}.")
        _verify_instance(key, created_id, args)
        if not args.no_save_known_good:
            known_good.append(_build_known_good_entry(created_id, offer, image))
            save_known_good(known_good, args.known_good_file)
        return 0
    _die("Could not create instance from any suitable offer.")


def cmd_logs(key: str, args: argparse.Namespace) -> int:
    try:
        logs = instance_logs(key, int(args.instance_id))
        print(logs)
    except (requests.RequestException, ValueError, RuntimeError):
        _die("Failed to fetch instance logs.")
    return 0


def cmd_health(key: str, args: argparse.Namespace) -> int:
    if not _health_ok(args.url.rstrip("/")):
        _die('health check failed (expect HTTP 200 with {"ok": true})')
    return 0


def main(argv: List[str] = None, *, service_api_key: Optional[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Manage Vast.ai instances for video-subtitle-remover API."
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("VAST_API_KEY"),
        help="Vast.ai API key (defaults to VAST_API_KEY env var)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="List matching instances")
    sub.add_parser("list", help="Alias of status (OmniVoice-style verb)")

    sub.add_parser("stop", help="Delete all matching instances")
    sub.add_parser("destroy-all", help="Alias of stop (OmniVoice-style verb)")

    p_health = sub.add_parser("health", help="Check <url>/health (no API key needed)")
    p_health.add_argument("url", help="Public base URL of the instance")

    p_start = sub.add_parser("start", help="Verify and reuse a running instance or create one")
    p_start.add_argument("--image", default="", help="Docker image (defaults to latest digest)")
    p_start.add_argument("--label", default=DEFAULT_LABEL, help="Instance label")
    p_start.add_argument("--disk", type=int, default=DEFAULT_DISK, help="Disk size in GB")
    p_start.add_argument("--gpu", default="", help="GPU name filter (default: preference order 3090 Ti -> 3090 -> 4090)")
    p_start.add_argument("--min-vram-mb", type=int, default=DEFAULT_MIN_VRAM_MB, help="Minimum VRAM in MB")
    p_start.add_argument(
        "--max-price",
        type=float,
        default=DEFAULT_MAX_PRICE,
        help=f"Max $/hour per offer (default {DEFAULT_MAX_PRICE}; 0 disables the cap)",
    )
    p_start.add_argument("--timeout", type=int, default=600, help="Seconds to wait for running")
    p_start.add_argument("--health-timeout", type=int, default=300, help="Seconds to wait for /health")
    p_start.add_argument("--interval", type=int, default=10, help="Polling interval seconds")
    p_start.add_argument("--show-logs", action="store_true", help="Print logs after startup")
    p_start.add_argument(
        "--known-good-file",
        default=KNOWN_GOOD_FILE,
        help="Path to known-good instances JSON ledger",
    )
    p_start.add_argument(
        "--no-save-known-good",
        action="store_true",
        help="Do not append a successful instance to the known-good ledger",
    )

    p_logs = sub.add_parser("logs", help="Fetch logs for an instance")
    p_logs.add_argument("instance_id", help="Instance ID")

    args = parser.parse_args(argv)
    # health 不需要 Vast API key；其余命令必须解析出 key
    key = None if args.command == "health" else (args.api_key or _api_key())

    commands = {
        "status": cmd_status,
        "list": cmd_status,
        "stop": cmd_stop,
        "destroy-all": cmd_stop,
        "start": cmd_start,
        "logs": cmd_logs,
        "health": cmd_health,
    }
    if args.command == "start" and service_api_key:
        return cmd_start(key, args, service_api_key=service_api_key)
    return commands[args.command](key, args)


if __name__ == "__main__":
    sys.exit(main())
