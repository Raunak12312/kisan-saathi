from server.datasource import DemoDataSource, DeviceInfo, FarmSnapshot, Reading
from server.farm import FarmProfile
from server.status import (
    Level,
    Severity,
    classify,
    describe_age_hi,
    evaluate_alerts,
    field_statuses,
)
from tests.conftest import NOW


def _reading(device: str, field: str, index: int, n: int, p: int, k: int, age_h: float) -> Reading:
    return Reading(device, field, index, int(NOW - age_h * 3600), n, p, k, index + 1, 100 + index,
                   "0x" + "ab" * 32)  # fmt: skip


def _snapshot(*readings: Reading, devices: tuple[DeviceInfo, ...] | None = None) -> FarmSnapshot:
    by_device: dict[str, list[Reading]] = {}
    for r in readings:
        by_device.setdefault(r.device_id, []).append(r)
    if devices is None:
        devices = tuple(DeviceInfo(d, rs[0].field_id, True, 0, 0) for d, rs in by_device.items())
    return FarmSnapshot("chain", NOW, devices, {d: tuple(rs) for d, rs in by_device.items()})


def test_classify_uses_profile_ratios(profile: FarmProfile) -> None:
    assert classify(100, 148, profile) is Level.LOW  # < 0.75 * 148 = 111
    assert classify(140, 148, profile) is Level.OK
    assert classify(230, 148, profile) is Level.HIGH  # > 1.5 * 148 = 222


def test_demo_scenario_alerts(profile: FarmProfile) -> None:
    snapshot = DemoDataSource(now=NOW).fetch(profile)
    statuses = field_statuses(snapshot, profile, now=NOW)
    alerts = evaluate_alerts(statuses, stale_after_hours=72)
    kinds = {(a.field_id, a.kind) for a in alerts}
    assert ("FIELD-A1", "nutrient_low") in kinds  # paddy nitrogen 92 vs 148
    assert ("FIELD-B7", "nutrient_high") in kinds  # sugarcane potassium 608 vs 214
    assert ("FIELD-C3", "device_revoked") in kinds
    assert not any(a.field_id == "FIELD-C3" and a.kind.startswith("nutrient") for a in alerts)
    # Most severe first: 608 is more than twice the baseline.
    assert alerts[0].severity is Severity.CRITICAL and alerts[0].field_id == "FIELD-B7"


def test_sudden_high_value_mentions_sensor_fault(profile: FarmProfile) -> None:
    snap = _snapshot(
        _reading("D1", "FIELD-B7", 0, 118, 27, 210, 12),
        _reading("D1", "FIELD-B7", 1, 118, 27, 608, 6),
    )
    alerts = evaluate_alerts(field_statuses(snap, profile, now=NOW), stale_after_hours=72)
    high = next(a for a in alerts if a.kind == "nutrient_high")
    assert "सेंसर की गड़बड़ी" in high.text_hi
    assert high.text_hi.startswith("गन्ने के खेत में")
    assert "608" in high.text_hi and "214" in high.text_hi


def test_sudden_change_within_range_is_reported(profile: FarmProfile) -> None:
    # 100 -> 160 is a 60 % jump (sudden), but 160 is within the normal range for 148.
    snap = _snapshot(
        _reading("D1", "FIELD-A1", 0, 100, 34, 182, 12),
        _reading("D1", "FIELD-A1", 1, 160, 34, 182, 6),
    )
    alerts = evaluate_alerts(field_statuses(snap, profile, now=NOW), stale_after_hours=72)
    assert [a.kind for a in alerts if a.field_id == "FIELD-A1"] == ["sudden_change"]


def test_stale_data_alert_and_disable(profile: FarmProfile) -> None:
    snap = _snapshot(_reading("D1", "FIELD-A1", 0, 148, 34, 182, 24 * 5))
    statuses = field_statuses(snap, profile, now=NOW)
    stale = [a for a in evaluate_alerts(statuses, stale_after_hours=72) if a.kind == "stale"]
    assert len(stale) == 1 and "5 दिन" in stale[0].text_hi
    assert not [a for a in evaluate_alerts(statuses, stale_after_hours=0) if a.kind == "stale"]


def test_field_without_active_sensor(profile: FarmProfile) -> None:
    revoked = DeviceInfo("OLD", "FIELD-A1", False, 0, int(NOW))
    snap = _snapshot(_reading("OLD", "FIELD-A1", 0, 10, 1, 1, 1), devices=(revoked,))
    statuses = field_statuses(snap, profile, now=NOW)
    paddy = next(s for s in statuses if s.profile.field_id == "FIELD-A1")
    # Readings from a revoked device are never used as the field's status.
    assert paddy.latest is None
    kinds = {a.kind for a in evaluate_alerts(statuses, stale_after_hours=72)}
    assert {"no_sensor", "device_revoked"} <= kinds


def test_alert_ids_are_stable_across_refreshes(profile: FarmProfile) -> None:
    def ids() -> list[str]:
        snap = DemoDataSource(now=NOW).fetch(profile)
        return [a.id for a in evaluate_alerts(field_statuses(snap, profile, now=NOW),
                                              stale_after_hours=72)]  # fmt: skip

    assert ids() == ids()


def test_describe_age_hi() -> None:
    assert describe_age_hi(0.2) == "अभी कुछ देर पहले"
    assert describe_age_hi(6) == "6 घंटे पहले"
    assert describe_age_hi(72) == "3 दिन पहले"
