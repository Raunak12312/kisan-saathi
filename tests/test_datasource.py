import json
from pathlib import Path

import pytest

from server.datasource import (
    CROPLEDGER_VIEW_ABI,
    ChainDataSource,
    DataSourceError,
    decode_bytes32_id,
)
from server.farm import FarmProfile

REPO_ABI = Path(__file__).resolve().parents[2] / "abi" / "CropLedger.json"


def b32(text: str) -> bytes:
    return text.encode("ascii").ljust(32, b"\0")


class _Call:
    def __init__(self, value):
        self._value = value

    def call(self):
        if isinstance(self._value, Exception):
            raise self._value
        return self._value


class FakeFunctions:
    """Mimics ``contract.functions`` for a tiny in-memory CropLedger."""

    def __init__(self, devices, readings, fail=False):
        self.devices = devices  # list of (id, field, active)
        self.readings = readings  # id -> list of (ts, n, p, k)
        self.fail = fail

    def getDeviceCount(self):
        return _Call(RuntimeError("rpc down") if self.fail else len(self.devices))

    def deviceIdAt(self, i):
        return _Call(b32(self.devices[i][0]))

    def getDevice(self, raw_id):
        dev = next(d for d in self.devices if b32(d[0]) == raw_id)
        return _Call(("0x" + "11" * 20, 0, dev[2], 1, 0 if dev[2] else 2, b32(dev[1]), b"\0" * 32))

    def getReadingCount(self, raw_id):
        return _Call(len(self.readings.get(raw_id.rstrip(b"\0").decode(), [])))

    def getReading(self, raw_id, index):
        ts, n, p, k = self.readings[raw_id.rstrip(b"\0").decode()][index]
        return _Call((ts, n, p, k, index + 1, 1000 + index, bytes([index]) * 32))


class FakeContract:
    def __init__(self, functions):
        self.functions = functions


def test_view_abi_matches_repository_abi() -> None:
    if not REPO_ABI.is_file():
        pytest.skip("CropLedger ABI not available (voice-assistant used outside the repo)")
    repo = {e["name"]: e for e in json.loads(REPO_ABI.read_text()) if e.get("type") == "function"}
    for entry in CROPLEDGER_VIEW_ABI:
        assert entry["name"] in repo, entry["name"]
        theirs = repo[entry["name"]]
        assert [i["type"] for i in entry["inputs"]] == [i["type"] for i in theirs["inputs"]]
        assert entry["outputs"] == theirs["outputs"], entry["name"]


def test_chain_source_filters_to_farm_fields_and_keeps_recent_history(
    profile: FarmProfile,
) -> None:
    functions = FakeFunctions(
        devices=[("CL-DEV-0001", "FIELD-A1", True), ("OTHER", "FIELD-ZZ", True)],
        readings={"CL-DEV-0001": [(1000 + i, 140 + i, 30, 180) for i in range(8)],
                  "OTHER": [(1, 1, 1, 1)]},
    )  # fmt: skip
    snapshot = ChainDataSource(FakeContract(functions), history=3).fetch(profile)
    assert snapshot.source == "chain"
    assert [d.device_id for d in snapshot.devices] == ["CL-DEV-0001"]
    rows = snapshot.readings["CL-DEV-0001"]
    assert [r.index for r in rows] == [5, 6, 7]
    latest = snapshot.latest_reading("FIELD-A1")
    assert latest is not None and latest.n == 147 and latest.block_number == 1007
    assert latest.payload_hash == "0x" + "07" * 32


def test_chain_source_wraps_rpc_errors(profile: FarmProfile) -> None:
    source = ChainDataSource(FakeContract(FakeFunctions([], {}, fail=True)))
    with pytest.raises(DataSourceError, match="rpc down"):
        source.fetch(profile)


def test_decode_bytes32_id() -> None:
    assert decode_bytes32_id(b32("FIELD-A1")) == "FIELD-A1"
    assert decode_bytes32_id(b"\xff" * 32).startswith("0x")
