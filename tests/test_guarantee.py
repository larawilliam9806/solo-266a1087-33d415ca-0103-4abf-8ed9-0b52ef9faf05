"""Recovery-point guarantees: ledger, service and HTTP semantics."""

from __future__ import annotations

import asyncio

import pytest

from app.budget import EgressLedger
from app.errors import GuaranteeUnfunded, QuotaExhausted
from app.guarantee import GuaranteeManager
from app.store import NearStore, RestoreService
from offsite.main import create_app as create_origin_app
from tests.conftest import (
    RunningServer,
    build_sample,
    free_port,
    make_api_server,
)


# ---------------------------------------------------------------------------
# Ledger-level accounting
# ---------------------------------------------------------------------------


def test_guarantee_hold_isolates_bytes_from_shared_balance():
    ledger = EgressLedger(4096)
    assert ledger.hold_guarantee(2048)
    assert ledger.guaranteed_bytes == 2048
    assert ledger.remaining_bytes == 2048
    assert ledger.reserve(2048) is not None
    # The 2048 held for the guarantee cannot be spent by an ordinary fetch.
    assert ledger.reserve(1) is None


def test_guarantee_hold_refused_when_balance_is_short():
    ledger = EgressLedger(4096)
    assert ledger.reserve(3072) is not None
    assert not ledger.hold_guarantee(2048)
    assert ledger.guaranteed_bytes == 0
    assert ledger.snapshot().reserved_bytes == 3072


def test_guaranteed_fetch_settles_like_any_other_transfer():
    ledger = EgressLedger(4096)
    assert ledger.hold_guarantee(1024)
    ticket = ledger.reserve_guaranteed(1024)
    assert ticket is not None
    assert ledger.guaranteed_bytes == 0
    assert ledger.snapshot().reserved_bytes == 1024
    ledger.settle(ticket, 1024, charged_bytes=1000)
    snapshot = ledger.snapshot()
    assert snapshot.used_bytes == 1000
    assert snapshot.reserved_bytes == 0
    # The 24 unused bytes went back to the shared balance, not back to the
    # guarantee (that one chance has been used).
    assert snapshot.remaining_bytes == 4096 - 1000


def test_release_returns_unused_guarantee():
    ledger = EgressLedger(4096)
    assert ledger.hold_guarantee(2048)
    ledger.release_guarantee(1024)
    assert ledger.guaranteed_bytes == 1024
    assert ledger.remaining_bytes == 3072
    with pytest.raises(RuntimeError):
        ledger.release_guarantee(4096)


# ---------------------------------------------------------------------------
# Service-level behaviour with the guarantee manager
# ---------------------------------------------------------------------------


class FlakyOrigin:
    """Fetches real block bytes but can fail after a given number of bytes."""

    def __init__(self, manifest) -> None:
        self.manifest = manifest
        self.calls: list[tuple[str, int]] = []
        self.fail_with: Exception | None = None
        self.bytes_before_failure = 0

    async def fetch_block(self, restore_point, spec, *, on_bytes_read, chunk_size=None):
        self.calls.append((restore_point, spec.index))
        body = spec_body(restore_point, spec.index, spec.length)
        if self.fail_with is not None:
            reported = min(self.bytes_before_failure, len(body))
            if reported:
                on_bytes_read(reported)
            raise self.fail_with
        on_bytes_read(len(body))
        return body


def spec_body(restore_point: str, index: int, length: int) -> bytes:
    from tests.conftest import make_bytes

    return make_bytes(f"{restore_point}:{index}", length)


def build_guaranteed_service(tmp_path, *, budget, blocks=2, size=1024):
    from common.manifest import parse_manifest
    import hashlib

    specs = []
    for index in range(blocks):
        body = spec_body("rp", index, size)
        specs.append(
            {
                "index": index,
                "length": size,
                "sha256": hashlib.sha256(body).hexdigest(),
                "file": f"{index:06d}.blk",
            }
        )
    manifest = parse_manifest({"restore_points": [{"id": "rp", "blocks": specs}]})
    ledger = EgressLedger(budget)
    near = NearStore(tmp_path / "local")
    guarantees = GuaranteeManager(ledger=ledger, near_store=near, manifest=manifest)
    origin = FlakyOrigin(manifest)
    service = RestoreService(
        near_store=near, ledger=ledger, origin=origin, guarantees=guarantees
    )
    return manifest, origin, service, guarantees


async def test_guaranteed_block_uses_its_set_aside_then_retry_needs_shared(tmp_path):
    manifest, origin, service, guarantees = build_guaranteed_service(
        tmp_path, budget=2048
    )
    result = guarantees.set_guarantee(
        "rp", guarantees.mismatching_blocks("rp")
    )
    assert result["retained_bytes"] == 2048
    assert service.ledger.remaining_bytes == 0

    # Both guaranteed blocks still fetch with a zero shared balance.
    spec0 = manifest.require_block("rp", 0)
    spec1 = manifest.require_block("rp", 1)
    first = await service.get_block("rp", spec0)
    assert first.source == "origin"
    second = await service.get_block("rp", spec1)
    assert second.source == "origin"
    assert guarantees.retained_blocks() == []
    assert service.ledger.snapshot().used_bytes == 2048

    # A retry of block 0 has no guarantee left and no shared balance.
    with pytest.raises(QuotaExhausted):
        await service.get_block("rp", spec0)


async def test_guaranteed_failure_returns_unused_bytes_to_shared(tmp_path):
    from app.errors import OriginTruncated

    manifest, origin, service, guarantees = build_guaranteed_service(
        tmp_path, budget=2048
    )
    guarantees.set_guarantee("rp", guarantees.mismatching_blocks("rp"))
    # Release the second block's set-aside so the shared balance has 1024.
    guarantees._blocks.pop(1)
    service.ledger.release_guarantee(1024)
    assert service.ledger.remaining_bytes == 1024

    origin.fail_with = OriginTruncated("short")
    origin.bytes_before_failure = 600
    spec = manifest.require_block("rp", 0)
    with pytest.raises(OriginTruncated):
        await service.get_block("rp", spec)
    snapshot = service.ledger.snapshot()
    assert snapshot.used_bytes == 600
    assert snapshot.guaranteed_bytes == 0
    assert snapshot.remaining_bytes == 2048 - 600
    # The truncated guaranteed attempt counted as the one guaranteed try.
    assert guarantees.has_retained("rp", 0) is False


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------


async def start_stack(tmp_path, *, budget, points):
    sample = build_sample(tmp_path / "data", points)
    origin_app = create_origin_app(root=sample.origin_root, manifest=sample.manifest)
    origin = RunningServer(origin_app, free_port())
    await origin.start()
    api = make_api_server(sample, origin.base_url, free_port(), budget=budget)
    await api.server.start()
    return sample, api, origin


async def test_query_returns_restore_point_blocks_and_total(tmp_path):
    sample, api, origin = await start_stack(
        tmp_path,
        budget=4096,
        points={
            "rp-a": {"blocks": 4, "missing_local": {1, 2}, "size": 1024},
            "rp-b": {"blocks": 2, "size": 1024},
        },
    )
    try:
        async with api.client() as client:
            empty = await client.get("/guarantee")
            assert empty.json()["guarantee"] == {
                "restore_point": None,
                "blocks": [],
                "retained_block_count": 0,
                "retained_bytes": 0,
                "used_blocks": [],
            }
            created = await client.put(
                "/guarantee", json={"restore_point": "rp-a"}
            )
        assert created.status_code == 200
        guarantee = created.json()["guarantee"]
        assert guarantee["restore_point"] == "rp-a"
        assert [b["index"] for b in guarantee["blocks"]] == [1, 2]
        assert guarantee["retained_bytes"] == 2048
        assert created.json()["budget"]["guaranteed_bytes"] == 2048
        assert created.json()["budget"]["remaining_bytes"] == 2048

        async with api.client() as client:
            # Taking block 1 consumes its set-aside; block 2 stays reserved.
            response = await client.get("/restore-points/rp-a/blocks/1")
            assert response.status_code == 200
            assert response.headers["x-block-source"] == "origin"
            query = (await client.get("/guarantee")).json()["guarantee"]
        assert query["restore_point"] == "rp-a"
        assert [b["index"] for b in query["blocks"]] == [2]
        assert query["retained_bytes"] == 1024
    finally:
        await api.server.stop()
        await origin.stop()


async def test_guarantee_is_actually_needed_to_fetch_locally_missing_blocks(tmp_path):
    sample, api, origin = await start_stack(
        tmp_path,
        budget=2048,
        points={"rp": {"blocks": 2, "missing_local": {0, 1}, "size": 1024}},
    )
    try:
        async with api.client() as client:
            await client.put("/guarantee", json={"restore_point": "rp"})
            first = await client.get("/restore-points/rp/blocks/0")
            second = await client.get("/restore-points/rp/blocks/1")
            retry = await client.get("/restore-points/rp/blocks/0")
        assert first.status_code == 200
        assert second.status_code == 200
        assert retry.status_code == 507
        assert retry.json()["error"]["code"] == "origin_budget_exhausted"
    finally:
        await api.server.stop()
        await origin.stop()


async def test_unguaranteed_block_cannot_touch_the_set_aside(tmp_path):
    sample, api, origin = await start_stack(
        tmp_path,
        budget=4096,
        points={
            "rp-a": {"blocks": 2, "missing_local": {0, 1}, "size": 1024},
            "rp-b": {"blocks": 1, "missing_local": {0}, "size": 1024},
        },
    )
    try:
        async with api.client() as client:
            await client.put("/guarantee", json={"restore_point": "rp-a"})
            other = await client.get("/restore-points/rp-b/blocks/0")
  # rp-a's 2048 is held; 2048 shared balance remains.
        assert other.status_code == 200
        assert api.ledger.remaining_bytes == 1024
        assert api.ledger.guaranteed_bytes == 2048

        async with api.client() as client:
            # Fire rp-b again: shared balance is 1024 -> still one block.
            again = await client.get("/restore-points/rp-b/blocks/0")
        assert again.status_code == 200
        async with api.client() as client:
            third = await client.get("/restore-points/rp-b/blocks/0")
        assert third.status_code == 507
        # The guarantee is intact throughout.
        assert api.ledger.guaranteed_bytes == 2048
    finally:
        await api.server.stop()
        await origin.stop()


async def test_release_returns_unused_and_never_interrupts_inflight(tmp_path):
    sample = build_sample(
        tmp_path / "data", {"rp": {"blocks": 1, "missing_local": {0}, "size": 256 * 1024}}
    )
    origin_app = create_origin_app(
        root=sample.origin_root, manifest=sample.manifest, rate_bytes_per_sec=64 * 1024
    )
    origin = RunningServer(origin_app, free_port())
    await origin.start()
    api = make_api_server(sample, origin.base_url, free_port(), budget=1024 * 1024)
    await api.server.start()
    try:
        async with api.client() as client:
            await client.put("/guarantee", json={"restore_point": "rp"})
            get_task = asyncio.create_task(
                client.get("/restore-points/rp/blocks/0")
            )
            for _ in range(500):
                if api.runtime.service.in_flight_fetches:
                    break
                await asyncio.sleep(0.01)
            # The set-aside has already become this fetch's reservation.
            assert api.runtime.service.in_flight_fetches == 1
            released = await client.delete("/guarantee")
            response = await get_task
        assert released.status_code == 200
        assert released.json()["guarantee"]["action"] == "released"
        assert released.json()["guarantee"]["released_bytes"] == 0
        assert response.status_code == 200
        assert response.content == sample.blocks[("rp", 0)]
        snapshot = api.ledger.snapshot()
        assert snapshot.reserved_bytes == 0
        assert snapshot.guaranteed_bytes == 0
        assert snapshot.used_bytes == 256 * 1024
    finally:
        await api.server.stop()
        await origin.stop()


async def test_switching_reuses_unused_bytes_and_keeps_old_when_short(tmp_path):
    sample, api, origin = await start_stack(
        tmp_path,
        budget=4096,
        points={
            "rp-a": {"blocks": 2, "missing_local": {0, 1}, "size": 1024},
            "rp-b": {"blocks": 3, "missing_local": {0, 1, 2}, "size": 1024},
        },
    )
    try:
        async with api.client() as client:
            await client.put("/guarantee", json={"restore_point": "rp-a"})
            # Spend one guaranteed block's set-aside, then switch to rp-b.
            await client.get("/restore-points/rp-a/blocks/0")
            switched = await client.put(
                "/guarantee", json={"restore_point": "rp-b"}
            )
            assert switched.status_code == 200
            guarantee = switched.json()["guarantee"]
            assert guarantee["restore_point"] == "rp-b"
            assert guarantee["retained_bytes"] == 3072

            # Shrinking works too.  rp-a's one unused 1024-byte set-aside is
            # the only funding left; the shared balance is zero.
            shrunk = await client.put(
                "/guarantee", json={"restore_point": "rp-a"}
            )
            assert shrunk.status_code == 200
            assert shrunk.json()["guarantee"]["retained_bytes"] == 1024

            # An unknown point never touches the active guarantee.
            refused = await client.put(
                "/guarantee", json={"restore_point": "rp-c"}
            )
            assert refused.status_code == 404
            assert refused.json()["error"]["code"] == "restore_point_not_found"
            query = (await client.get("/guarantee")).json()["guarantee"]
        assert query["restore_point"] == "rp-a"
        assert query["retained_bytes"] == 1024
    finally:
        await api.server.stop()
        await origin.stop()


async def test_switch_keeps_previous_guarantee_when_unfunded(tmp_path):
    sample, api, origin = await start_stack(
        tmp_path,
        budget=3072,
        points={
            "rp-a": {"blocks": 2, "missing_local": {0, 1}, "size": 1024},
            "rp-b": {"blocks": 3, "missing_local": set(), "size": 1024},
            "rp-c": {"blocks": 4, "missing_local": {0, 1, 2, 3}, "size": 1024},
        },
    )
    try:
        async with api.client() as client:
            await client.put("/guarantee", json={"restore_point": "rp-a"})
            # Fetching rp-a block 0 consumes its set-aside; block 1 stays.
            await client.get("/restore-points/rp-a/blocks/0")
            # Spend the whole shared balance? Instead check the unfunded path:
            # rp-c needs 4096, but only 1024 guaranteed + 2048 shared = 3072.
            refused = await client.put(
                "/guarantee", json={"restore_point": "rp-c"}
            )
            assert refused.status_code == 507
            assert refused.json()["error"]["code"] == "guarantee_unfunded"
            # rp-a is still active with its one unused block.
            query = (await client.get("/guarantee")).json()["guarantee"]
        assert query["restore_point"] == "rp-a"
        assert [b["index"] for b in query["blocks"]] == [1]
        assert query["retained_bytes"] == 1024
        assert api.ledger.guaranteed_bytes == 1024
    finally:
        await api.server.stop()
        await origin.stop()


async def test_setting_a_guarantee_never_disturbs_near_reads(tmp_path):
    sample, api, origin = await start_stack(
        tmp_path,
        budget=1024,
        points={"rp": {"blocks": 2, "missing_local": {1}, "size": 1024}},
    )
    try:
        async with api.client() as client:
            await client.put("/guarantee", json={"restore_point": "rp"})
            near = await client.get("/restore-points/rp/blocks/0")
        assert near.status_code == 200
        assert near.headers["x-block-source"] == "near"
        assert api.ledger.snapshot().used_bytes == 0
    finally:
        await api.server.stop()
        await origin.stop()


async def test_unknown_restore_point_rejected(tmp_path):
    sample, api, origin = await start_stack(
        tmp_path, budget=4096, points={"rp": {"blocks": 1, "missing_local": {0}}}
    )
    try:
        async with api.client() as client:
            response = await client.put("/guarantee", json={"restore_point": "nope"})
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "restore_point_not_found"
        assert api.ledger.guaranteed_bytes == 0
    finally:
        await api.server.stop()
        await origin.stop()


async def test_block_already_fetching_when_guarantee_is_set_counts_as_used(tmp_path):
    sample = build_sample(
        tmp_path / "data",
        {"rp": {"blocks": 2, "missing_local": {0, 1}, "size": 256 * 1024}},
    )
    origin_app = create_origin_app(
        root=sample.origin_root, manifest=sample.manifest, rate_bytes_per_sec=64 * 1024
    )
    origin = RunningServer(origin_app, free_port())
    await origin.start()
    api = make_api_server(sample, origin.base_url, free_port(), budget=1024 * 1024)
    await api.server.start()
    try:
        async with api.client() as client:
            # Block 0 is already being fetched from the origin...
            get_task = asyncio.create_task(
                client.get("/restore-points/rp/blocks/0")
            )
            for _ in range(500):
                if 0 in api.runtime.service.in_flight_indices("rp"):
                    break
                await asyncio.sleep(0.01)
            # ...so setting the guarantee must not reserve a second chance.
            created = await client.put("/guarantee", json={"restore_point": "rp"})
            response = await get_task
        assert created.status_code == 200
        guarantee = created.json()["guarantee"]
        assert [b["index"] for b in guarantee["blocks"]] == [1]
        assert guarantee["retained_bytes"] == 256 * 1024
        assert response.status_code == 200
    finally:
        await api.server.stop()
        await origin.stop()
