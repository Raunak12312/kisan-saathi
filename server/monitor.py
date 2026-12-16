"""Keeps the latest farm snapshot and the list of alerts announced so far.

The server refreshes the snapshot in the background every
``DATA_REFRESH_S`` seconds. Each new alert gets an increasing sequence
number; the browser polls ``/api/alerts?after=<seq>`` and speaks only alerts
it has not heard yet.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from server.datasource import DataSourceError, FarmDataSource, FarmSnapshot
from server.farm import FarmProfile
from server.status import Alert, FieldStatus, evaluate_alerts, field_statuses

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnnouncedAlert:
    """An alert plus its position in the announcement sequence."""

    seq: int
    alert: Alert
    first_seen: float


class FarmMonitor:
    """Thread-safe holder of the current farm state and alert history."""

    def __init__(
        self,
        profile: FarmProfile,
        source: FarmDataSource,
        *,
        stale_after_hours: float,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """*clock* is injectable so tests can control "now"."""
        self.profile = profile
        self._source = source
        self._stale_after_hours = stale_after_hours
        self._clock = clock
        self._lock = threading.Lock()
        self._snapshot: FarmSnapshot | None = None
        self._statuses: list[FieldStatus] = []
        self._alerts: list[Alert] = []
        self._announced: dict[str, AnnouncedAlert] = {}
        self._seq = 0
        self.last_error: str | None = None
        self.last_refresh: float | None = None

    def refresh(self) -> bool:
        """Fetch fresh data and update alerts. Returns ``False`` (and keeps old data) on error."""
        try:
            snapshot = self._source.fetch(self.profile)
        except DataSourceError as exc:
            log.warning("Farm data refresh failed: %s", exc)
            with self._lock:
                self.last_error = str(exc)
            return False
        now = self._clock()
        statuses = field_statuses(snapshot, self.profile, now=now)
        alerts = evaluate_alerts(statuses, stale_after_hours=self._stale_after_hours)
        with self._lock:
            self._snapshot = snapshot
            self._statuses = statuses
            self._alerts = alerts
            for alert in alerts:
                if alert.id not in self._announced:
                    self._seq += 1
                    self._announced[alert.id] = AnnouncedAlert(self._seq, alert, now)
            self.last_error = None
            self.last_refresh = now
        return True

    @property
    def ready(self) -> bool:
        """True once at least one refresh has succeeded."""
        with self._lock:
            return self._snapshot is not None

    def current(self) -> tuple[FarmSnapshot | None, list[FieldStatus], list[Alert]]:
        """The latest snapshot, field statuses and currently active alerts."""
        with self._lock:
            return self._snapshot, list(self._statuses), list(self._alerts)

    def alerts_after(self, seq: int) -> list[AnnouncedAlert]:
        """Active alerts first announced after sequence number *seq*, oldest first."""
        with self._lock:
            active = {a.id for a in self._alerts}
            return sorted(
                (a for a in self._announced.values() if a.seq > seq and a.alert.id in active),
                key=lambda a: a.seq,
            )

    def find_alert(self, alert_id: str) -> Alert | None:
        """Look up an announced alert by ID."""
        with self._lock:
            found = self._announced.get(alert_id)
            return found.alert if found else None

    @property
    def latest_seq(self) -> int:
        """Sequence number of the most recently announced alert."""
        with self._lock:
            return self._seq
