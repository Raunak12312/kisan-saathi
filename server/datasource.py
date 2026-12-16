"""Where the farm data comes from: the CropLedger contract, or built-in demo data.

Both sources return the same :class:`FarmSnapshot`, so the alert rules and
the assistant never need to know which one is in use.

* :class:`ChainDataSource` reads the deployed CropLedger contract over
  JSON-RPC (Polygon Amoy or a local Hardhat node). Every reading it returns
  was accepted by the contract, meaning it carried a valid signature from a
  registered device and a fresh nonce.
* :class:`DemoDataSource` returns fixed, clearly labelled sample data so the
  assistant can be tried without any blockchain.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from server.farm import FarmProfile

#: The subset of the CropLedger ABI the assistant needs (read-only view functions).
#: ``tests/test_datasource.py`` checks it against the repository's ``abi/CropLedger.json``.
CROPLEDGER_VIEW_ABI: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "getDeviceCount",
        "stateMutability": "view",
        "inputs": [],
        "outputs": [{"name": "", "type": "uint256", "internalType": "uint256"}],
    },
    {
        "type": "function",
        "name": "deviceIdAt",
        "stateMutability": "view",
        "inputs": [{"name": "index", "type": "uint256", "internalType": "uint256"}],
        "outputs": [{"name": "", "type": "bytes32", "internalType": "bytes32"}],
    },
    {
        "type": "function",
        "name": "getDevice",
        "stateMutability": "view",
        "inputs": [{"name": "deviceId", "type": "bytes32", "internalType": "bytes32"}],
        "outputs": [
            {
                "name": "",
                "type": "tuple",
                "internalType": "struct CropLedger.Device",
                "components": [
                    {"name": "signer", "type": "address", "internalType": "address"},
                    {"name": "lastNonce", "type": "uint64", "internalType": "uint64"},
                    {"name": "active", "type": "bool", "internalType": "bool"},
                    {"name": "registeredAt", "type": "uint64", "internalType": "uint64"},
                    {"name": "revokedAt", "type": "uint64", "internalType": "uint64"},
                    {"name": "fieldId", "type": "bytes32", "internalType": "bytes32"},
                    {"name": "firmwareHash", "type": "bytes32", "internalType": "bytes32"},
                ],
            }
        ],
    },
    {
        "type": "function",
        "name": "getReadingCount",
        "stateMutability": "view",
        "inputs": [{"name": "deviceId", "type": "bytes32", "internalType": "bytes32"}],
        "outputs": [{"name": "", "type": "uint256", "internalType": "uint256"}],
    },
    {
        "type": "function",
        "name": "getReading",
        "stateMutability": "view",
        "inputs": [
            {"name": "deviceId", "type": "bytes32", "internalType": "bytes32"},
            {"name": "index", "type": "uint256", "internalType": "uint256"},
        ],
        "outputs": [
            {
                "name": "",
                "type": "tuple",
                "internalType": "struct CropLedger.ReadingRecord",
                "components": [
                    {"name": "timestamp", "type": "uint64", "internalType": "uint64"},
                    {"name": "n", "type": "uint16", "internalType": "uint16"},
                    {"name": "p", "type": "uint16", "internalType": "uint16"},
                    {"name": "k", "type": "uint16", "internalType": "uint16"},
                    {"name": "nonce", "type": "uint64", "internalType": "uint64"},
                    {"name": "blockNumber", "type": "uint64", "internalType": "uint64"},
                    {"name": "payloadHash", "type": "bytes32", "internalType": "bytes32"},
                ],
            }
        ],
    },
]


class DataSourceError(RuntimeError):
    """Raised when farm data cannot be fetched."""


@dataclass(frozen=True)
class DeviceInfo:
    """A registered edge device as stored in the contract's registry."""

    device_id: str
    field_id: str
    active: bool
    registered_at: int
    revoked_at: int


@dataclass(frozen=True)
class Reading:
    """One N/P/K reading recorded on-chain (values in mg/kg)."""

    device_id: str
    field_id: str
    index: int
    timestamp: int
    n: int
    p: int
    k: int
    nonce: int
    block_number: int
    payload_hash: str

    def value(self, nutrient: str) -> int:
        """Return the value of ``"n"``, ``"p"`` or ``"k"``."""
        return int(getattr(self, nutrient))


@dataclass(frozen=True)
class FarmSnapshot:
    """Everything known about the farmer's fields at one moment."""

    source: str
    fetched_at: float
    devices: tuple[DeviceInfo, ...]
    #: Recent readings per device, oldest first.
    readings: dict[str, tuple[Reading, ...]] = field(default_factory=dict)
    #: Human-readable description of where the data came from.
    origin: str = ""

    def devices_in_field(self, field_id: str) -> list[DeviceInfo]:
        """Devices bound to *field_id*."""
        return [d for d in self.devices if d.field_id == field_id]

    def latest_reading(self, field_id: str, *, active_only: bool = True) -> Reading | None:
        """Most recent reading in *field_id* (by device timestamp)."""
        candidates = [
            r
            for d in self.devices_in_field(field_id)
            if d.active or not active_only
            for r in self.readings.get(d.device_id, ())
        ]
        return max(candidates, key=lambda r: (r.timestamp, r.block_number), default=None)


class FarmDataSource(Protocol):
    """Anything that can produce a :class:`FarmSnapshot` for a farm profile."""

    def fetch(self, profile: FarmProfile) -> FarmSnapshot:
        """Return the current snapshot for the fields in *profile*."""
        ...


def decode_bytes32_id(value: bytes) -> str:
    """Decode a CropLedger ``bytes32`` ID (ASCII, zero padded); fall back to hex."""
    raw = bytes(value).rstrip(b"\0")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        return "0x" + bytes(value).hex()
    return text if text.isprintable() else "0x" + bytes(value).hex()


class ChainDataSource:
    """Reads devices and readings from a deployed CropLedger contract."""

    def __init__(self, contract: Any, *, history: int = 5, origin: str = "") -> None:
        """*contract* is a web3 contract object (or a test double with ``.functions``)."""
        self._contract = contract
        self._history = history
        self._origin = origin

    @classmethod
    def connect(cls, rpc_url: str, address: str, *, timeout_s: float = 20.0) -> ChainDataSource:
        """Create a source for the contract at *address* reachable via *rpc_url*."""
        from web3 import Web3  # imported lazily: heavy, and unused in demo mode

        w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": timeout_s}))
        contract = w3.eth.contract(
            address=Web3.to_checksum_address(address), abi=CROPLEDGER_VIEW_ABI
        )
        return cls(contract, origin=f"CropLedger contract {address}")

    def fetch(self, profile: FarmProfile) -> FarmSnapshot:
        """Fetch the farmer's devices and their latest readings from the chain."""
        fn = self._contract.functions
        wanted = profile.field_ids
        try:
            devices: list[DeviceInfo] = []
            readings: dict[str, tuple[Reading, ...]] = {}
            for i in range(fn.getDeviceCount().call()):
                raw_id = fn.deviceIdAt(i).call()
                signer, _last, active, registered, revoked, raw_field, _fw = fn.getDevice(
                    raw_id
                ).call()
                field_id = decode_bytes32_id(raw_field)
                if field_id not in wanted:
                    continue
                device_id = decode_bytes32_id(raw_id)
                devices.append(DeviceInfo(device_id, field_id, bool(active), registered, revoked))
                count = fn.getReadingCount(raw_id).call()
                recent = []
                for index in range(max(0, count - self._history), count):
                    ts, n, p, k, nonce, block, payload_hash = fn.getReading(raw_id, index).call()
                    recent.append(
                        Reading(
                            device_id,
                            field_id,
                            index,
                            ts,
                            n,
                            p,
                            k,
                            nonce,
                            block,
                            "0x" + bytes(payload_hash).hex(),
                        )  # fmt: skip
                    )
                readings[device_id] = tuple(recent)
        except Exception as exc:  # web3 raises many unrelated exception types
            raise DataSourceError(f"Could not read the CropLedger contract: {exc}") from exc
        return FarmSnapshot(
            source="chain",
            fetched_at=time.time(),
            devices=tuple(devices),
            readings=readings,
            origin=self._origin,
        )


class DemoDataSource:
    """Fixed sample data relative to "now", for trying the assistant without a chain.

    The scenario: the paddy field is low on nitrogen, the sugarcane sensor
    suddenly reports a very high potassium value (a likely sensor fault), the
    groundnut field is fine, and one old groundnut sensor has been revoked.
    """

    def __init__(self, now: float | None = None) -> None:
        """*now* pins the clock (used by tests); defaults to the current time."""
        self._now = now

    def fetch(self, profile: FarmProfile) -> FarmSnapshot:
        """Return the demo snapshot (filtered to the fields in *profile*)."""
        now = int(self._now if self._now is not None else time.time())
        hour = 3600
        devices = [
            DeviceInfo("CL-DEV-0001", "FIELD-A1", True, now - 30 * 24 * hour, 0),
            DeviceInfo("CL-DEV-0002", "FIELD-B7", True, now - 30 * 24 * hour, 0),
            DeviceInfo("CL-DEV-0004", "FIELD-C3", True, now - 20 * 24 * hour, 0),
            DeviceInfo(
                "REVOKED-0007", "FIELD-C3", False, now - 60 * 24 * hour, now - 10 * 24 * hour
            ),
        ]
        series = {
            "CL-DEV-0001": [(150, 33, 181), (131, 34, 180), (92, 33, 183)],
            "CL-DEV-0002": [(117, 27, 212), (119, 28, 216), (117, 28, 608)],
            "CL-DEV-0004": [(97, 42, 152), (95, 41, 157), (98, 40, 160)],
            "REVOKED-0007": [(140, 80, 300)],
        }
        field_of = {d.device_id: d.field_id for d in devices}
        active = {d.device_id: d.active for d in devices}
        readings: dict[str, tuple[Reading, ...]] = {}
        block = 51_500_000
        for device_id, values in series.items():
            rows = []
            # Readings every 6 hours; the revoked device stopped reporting 15 days ago.
            offset_hours = 0 if active[device_id] else 15 * 24
            for i, (n, p, k) in enumerate(values):
                age_hours = (len(values) - i) * 6 + offset_hours
                block += 1
                rows.append(
                    Reading(
                        device_id,
                        field_of[device_id],
                        i,
                        now - age_hours * hour,
                        n,
                        p,
                        k,
                        i + 1,
                        block,
                        "0x" + f"{block:064x}",
                    )  # fmt: skip
                )
            readings[device_id] = tuple(rows)
        wanted = profile.field_ids
        kept = tuple(d for d in devices if d.field_id in wanted)
        return FarmSnapshot(
            source="demo",
            fetched_at=float(now),
            devices=kept,
            readings={d.device_id: readings[d.device_id] for d in kept},
            origin="built-in demo data (not from a blockchain)",
        )
