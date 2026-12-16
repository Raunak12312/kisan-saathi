from server.datasource import DemoDataSource
from server.farm import FarmProfile
from server.monitor import FarmMonitor
from tests.conftest import NOW


def test_alerts_are_announced_once(profile: FarmProfile) -> None:
    monitor = FarmMonitor(profile, DemoDataSource(now=NOW), stale_after_hours=72,
                          clock=lambda: NOW)  # fmt: skip
    monitor.refresh()
    first = monitor.alerts_after(0)
    assert first and [a.seq for a in first] == list(range(1, len(first) + 1))
    monitor.refresh()  # same data again: nothing new
    assert monitor.alerts_after(monitor.latest_seq) == []
    assert monitor.latest_seq == len(first)
    assert monitor.find_alert(first[0].alert.id) == first[0].alert
