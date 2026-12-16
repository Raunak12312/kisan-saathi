"""Rules that turn verified readings into field status and spoken alerts.

Every alert is written in Hindi and English from fixed templates, not by the
language model:
they must always state the right numbers and never give fertiliser doses.
The assistant only uses the LLM for free conversation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum

from server.datasource import FarmSnapshot, Reading
from server.farm import NUTRIENT_NAMES_EN, NUTRIENT_NAMES_HI, NUTRIENTS, FarmProfile, FieldProfile
from server.hindi import oblique

ADVISOR_HINT = "कृपया अपने कृषि सलाहकार से सलाह लें।"
SENSOR_HINT = "यह अचानक बदला है, इसलिए सेंसर की गड़बड़ी भी हो सकती है। एक बार सेंसर की जाँच करवा लें।"
ADVISOR_HINT_EN = "Please consult your farm advisor."
SENSOR_HINT_EN = "It changed suddenly, so the sensor may be faulty. Please get the sensor checked."


class Level(str, Enum):
    """Where a nutrient value sits relative to the field's baseline."""

    LOW = "low"
    OK = "ok"
    HIGH = "high"


class Severity(str, Enum):
    """How urgently the farmer should hear an alert."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True)
class Alert:
    """One problem to tell the farmer about."""

    id: str
    field_id: str
    kind: str
    severity: Severity
    text_hi: str
    text_en: str

    def text(self, lang: str) -> str:
        """The alert in *lang* (``"hi"`` or ``"en"``)."""
        return self.text_en if lang == "en" else self.text_hi


@dataclass
class NutrientStatus:
    """Status of one nutrient in the latest reading of a field."""

    nutrient: str
    value: int
    baseline: float
    level: Level
    previous: int | None = None
    sudden: bool = False


@dataclass
class FieldStatus:
    """Everything the assistant knows about one field."""

    profile: FieldProfile
    latest: Reading | None
    age_hours: float | None
    active_devices: int
    revoked_devices: int
    nutrients: list[NutrientStatus] = field(default_factory=list)

    @property
    def problems(self) -> list[NutrientStatus]:
        """Nutrients that are out of range or changed suddenly."""
        return [s for s in self.nutrients if s.level is not Level.OK or s.sudden]


def describe_duration_hi(hours: float) -> str:
    """A length of time in Hindi: ``"5 घंटे"`` below two days, otherwise ``"3 दिन"``."""
    if hours < 48:
        return f"{max(1, round(hours))} घंटे"
    return f"{round(hours / 24)} दिन"


def describe_age_hi(hours: float) -> str:
    """Describe how old a reading is, in Hindi ("3 घंटे पहले", "2 दिन पहले")."""
    if hours < 1:
        return "अभी कुछ देर पहले"
    return f"{describe_duration_hi(hours)} पहले"


def describe_duration_en(hours: float) -> str:
    """A length of time in English: ``"5 hours"`` below two days, otherwise ``"3 days"``."""
    if hours < 48:
        n = max(1, round(hours))
        return f"{n} hour" if n == 1 else f"{n} hours"
    return f"{round(hours / 24)} days"


def describe_age_en(hours: float) -> str:
    """Describe how old a reading is, in English ("3 hours ago", "2 days ago")."""
    if hours < 1:
        return "a few minutes ago"
    return f"{describe_duration_en(hours)} ago"


def classify(value: float, baseline: float, profile: FarmProfile) -> Level:
    """Compare *value* with *baseline* using the profile's thresholds."""
    if value < profile.low_ratio * baseline:
        return Level.LOW
    if value > profile.high_ratio * baseline:
        return Level.HIGH
    return Level.OK


def _previous_reading(snapshot: FarmSnapshot, latest: Reading) -> Reading | None:
    history = snapshot.readings.get(latest.device_id, ())
    earlier = [r for r in history if r.index < latest.index]
    return max(earlier, key=lambda r: r.index, default=None)


def field_statuses(
    snapshot: FarmSnapshot, profile: FarmProfile, *, now: float
) -> list[FieldStatus]:
    """Compute the status of every field in *profile* from *snapshot*."""
    statuses: list[FieldStatus] = []
    for fp in profile.fields:
        devices = snapshot.devices_in_field(fp.field_id)
        latest = snapshot.latest_reading(fp.field_id)
        status = FieldStatus(
            profile=fp,
            latest=latest,
            age_hours=None if latest is None else max(0.0, (now - latest.timestamp) / 3600),
            active_devices=sum(d.active for d in devices),
            revoked_devices=sum(not d.active for d in devices),
        )
        if latest is not None:
            previous = _previous_reading(snapshot, latest)
            for nutrient in NUTRIENTS:
                value = latest.value(nutrient)
                prev = previous.value(nutrient) if previous else None
                sudden = bool(prev and abs(value - prev) / prev > profile.sudden_change_ratio)
                status.nutrients.append(
                    NutrientStatus(
                        nutrient=nutrient,
                        value=value,
                        baseline=fp.baseline[nutrient],
                        level=classify(value, fp.baseline[nutrient], profile),
                        previous=prev,
                        sudden=sudden,
                    )
                )
        statuses.append(status)
    return statuses


def _alert_id(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _nutrient_alert(fs: FieldStatus, ns: NutrientStatus) -> Alert | None:
    name = oblique(fs.profile.name_hi)
    nutrient = NUTRIENT_NAMES_HI[ns.nutrient]
    field_en = fs.profile.english_name
    nutrient_en = NUTRIENT_NAMES_EN[ns.nutrient]
    baseline = round(ns.baseline)
    latest = fs.latest
    assert latest is not None  # nutrients only exist when there is a reading
    ref = (latest.device_id, latest.index, ns.nutrient)
    if ns.level is Level.LOW:
        severity = Severity.CRITICAL if ns.value < 0.5 * ns.baseline else Severity.WARNING
        text = (
            f"{name} में {nutrient} कम है। अभी {ns.value} है, जबकि आमतौर पर लगभग "
            f"{baseline} रहता है। {ADVISOR_HINT}"
        )
        text_en = (
            f"{nutrient_en.capitalize()} is low in the {field_en}. It is {ns.value} now, "
            f"while it is usually about {baseline}. {ADVISOR_HINT_EN}"
        )
        return Alert(_alert_id("low", fs.profile.field_id, *ref), fs.profile.field_id,
                     "nutrient_low", severity, text, text_en)  # fmt: skip
    if ns.level is Level.HIGH:
        severity = Severity.CRITICAL if ns.value > 2 * ns.baseline else Severity.WARNING
        hint = SENSOR_HINT if ns.sudden else ADVISOR_HINT
        text = (
            f"{name} में {nutrient} सामान्य से बहुत ज़्यादा है। अभी {ns.value} है, जबकि आमतौर पर "
            f"लगभग {baseline} रहता है। {hint}"
        )
        text_en = (
            f"{nutrient_en.capitalize()} in the {field_en} is far above normal. It is "
            f"{ns.value} now, while it is usually about {baseline}. "
            + (SENSOR_HINT_EN if ns.sudden else ADVISOR_HINT_EN)
        )
        return Alert(_alert_id("high", fs.profile.field_id, *ref), fs.profile.field_id,
                     "nutrient_high", severity, text, text_en)  # fmt: skip
    if ns.sudden:
        text = (
            f"{name} में {nutrient} अचानक बदल गया है। पहले {ns.previous} था, अब {ns.value} है। "
            "एक बार सेंसर की जाँच करवा लें।"
        )
        text_en = (
            f"{nutrient_en.capitalize()} in the {field_en} changed suddenly. It was "
            f"{ns.previous} before and is {ns.value} now. Please get the sensor checked."
        )
        return Alert(_alert_id("sudden", fs.profile.field_id, *ref), fs.profile.field_id,
                     "sudden_change", Severity.WARNING, text, text_en)  # fmt: skip
    return None


def evaluate_alerts(statuses: list[FieldStatus], *, stale_after_hours: float) -> list[Alert]:
    """Return the alerts for *statuses*, most severe first.

    Alert IDs are derived from the reading they describe, so the same problem
    produces the same ID on every refresh and is announced only once.
    ``stale_after_hours <= 0`` disables the "no new data" alert.
    """
    alerts: list[Alert] = []
    for fs in statuses:
        name = oblique(fs.profile.name_hi)
        name_en = fs.profile.english_name
        fid = fs.profile.field_id
        if fs.active_devices == 0:
            alerts.append(Alert(_alert_id("no_sensor", fid, fs.revoked_devices), fid,
                                "no_sensor", Severity.WARNING,
                                f"{name} में अभी कोई चालू सेंसर नहीं है।",
                                f"There is no working sensor in the {name_en} "
                                "right now."))  # fmt: skip
        if fs.revoked_devices:
            alerts.append(Alert(_alert_id("revoked", fid, fs.revoked_devices), fid,
                                "device_revoked", Severity.INFO,
                                f"{name} का एक पुराना सेंसर बंद कर दिया गया है। "
                                "उसकी पुरानी जानकारी पर भरोसा न करें।",
                                f"An old sensor in the {name_en} has been switched off. "
                                "Do not rely on its old readings."))  # fmt: skip
        if fs.latest is None:
            continue
        if stale_after_hours > 0 and fs.age_hours is not None and fs.age_hours > stale_after_hours:
            alerts.append(Alert(_alert_id("stale", fid, fs.latest.device_id, fs.latest.index),
                                fid, "stale", Severity.WARNING,
                                f"{name} के सेंसर से पिछले {describe_duration_hi(fs.age_hours)} "
                                "से कोई नई जानकारी नहीं आई है। कृपया सेंसर देख लें।",
                                f"No new data has come from the sensor in the {name_en} for "
                                f"the last {describe_duration_en(fs.age_hours)}. "
                                "Please check the sensor."))  # fmt: skip
        for ns in fs.nutrients:
            alert = _nutrient_alert(fs, ns)
            if alert:
                alerts.append(alert)
    order = {Severity.CRITICAL: 0, Severity.WARNING: 1, Severity.INFO: 2}
    return sorted(alerts, key=lambda a: order[a.severity])
