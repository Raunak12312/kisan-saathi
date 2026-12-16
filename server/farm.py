"""The farmer's profile: who they are and which CropLedger fields they own.

The profile is a small JSON file (``config/farm_profile.json``). It maps the
on-chain field IDs (``FIELD-A1``) to names a farmer actually uses ("धान का
खेत", the paddy field), with their English names, and holds the normal nutrient level for each field,
which the alert rules compare against.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

NUTRIENTS: tuple[str, ...] = ("n", "p", "k")

#: Spoken Hindi names of the nutrients stored on-chain.
NUTRIENT_NAMES_HI: dict[str, str] = {
    "n": "नाइट्रोजन",
    "p": "फॉस्फोरस",
    "k": "पोटैशियम",
}

#: Spoken English names of the nutrients stored on-chain.
NUTRIENT_NAMES_EN: dict[str, str] = {
    "n": "nitrogen",
    "p": "phosphorus",
    "k": "potassium",
}


class ProfileError(ValueError):
    """Raised when the farm profile file is missing or malformed."""


@dataclass(frozen=True)
class FieldProfile:
    """One field the farmer owns, with its normal (baseline) nutrient levels in mg/kg."""

    field_id: str
    name_hi: str
    crop_hi: str
    baseline: dict[str, float]
    #: English name ("paddy field"); falls back to "field <ID>" when not set.
    name_en: str = ""
    crop_en: str = ""

    @property
    def english_name(self) -> str:
        """The field's English name, without an article ("paddy field")."""
        return self.name_en or f"field {self.field_id}"


@dataclass(frozen=True)
class FarmProfile:
    """The farmer and their fields, plus the thresholds the alert rules use."""

    fields: tuple[FieldProfile, ...]
    #: Optional. Empty means the assistant greets and talks without any name.
    farmer_name: str = ""
    #: The farmer's name in Latin letters, for the English voice (which cannot
    #: read Devanagari). Falls back to ``farmer_name``.
    farmer_name_en: str = ""
    #: A nutrient below ``low_ratio * baseline`` is reported as low.
    low_ratio: float = 0.75
    #: A nutrient above ``high_ratio * baseline`` is reported as high.
    high_ratio: float = 1.5
    #: A change larger than this fraction between two readings is "sudden".
    sudden_change_ratio: float = 0.5

    def farmer(self, lang: str) -> str:
        """How to address the farmer in *lang* (``"hi"`` or ``"en"``)."""
        if lang == "en":
            return self.farmer_name_en or self.farmer_name
        return self.farmer_name

    def field_by_id(self, field_id: str) -> FieldProfile | None:
        """Return the field with *field_id*, or ``None`` if the farmer does not own it."""
        return next((f for f in self.fields if f.field_id == field_id), None)

    @property
    def field_ids(self) -> set[str]:
        """IDs of every field in the profile."""
        return {f.field_id for f in self.fields}


def _require(data: dict, key: str, where: str) -> object:
    if key not in data:
        raise ProfileError(f"{where}: missing required key {key!r}")
    return data[key]


def parse_profile(data: dict) -> FarmProfile:
    """Validate a decoded JSON profile and build a :class:`FarmProfile`."""
    raw_fields = _require(data, "fields", "profile")
    if not isinstance(raw_fields, list) or not raw_fields:
        raise ProfileError("profile: 'fields' must be a non-empty list")
    fields: list[FieldProfile] = []
    for i, raw in enumerate(raw_fields):
        where = f"fields[{i}]"
        baseline = _require(raw, "baseline", where)
        missing = [n for n in NUTRIENTS if n not in baseline]
        if missing:
            raise ProfileError(f"{where}: baseline is missing {missing}")
        if any(float(baseline[n]) <= 0 for n in NUTRIENTS):
            raise ProfileError(f"{where}: baseline values must be positive")
        fields.append(
            FieldProfile(
                field_id=str(_require(raw, "field_id", where)),
                name_hi=str(_require(raw, "name_hi", where)),
                crop_hi=str(raw.get("crop_hi", "")),
                baseline={n: float(baseline[n]) for n in NUTRIENTS},
                name_en=str(raw.get("name_en", "")),
                crop_en=str(raw.get("crop_en", "")),
            )
        )
    ids = [f.field_id for f in fields]
    if len(ids) != len(set(ids)):
        raise ProfileError("profile: field IDs must be unique")
    thresholds = data.get("thresholds", {})
    profile = FarmProfile(
        farmer_name=str(data.get("farmer_name", "")).strip(),
        fields=tuple(fields),
        farmer_name_en=str(data.get("farmer_name_en", "")).strip(),
        low_ratio=float(thresholds.get("low_ratio", 0.75)),
        high_ratio=float(thresholds.get("high_ratio", 1.5)),
        sudden_change_ratio=float(thresholds.get("sudden_change_ratio", 0.5)),
    )
    if not 0 < profile.low_ratio < 1 < profile.high_ratio:
        raise ProfileError("thresholds: need 0 < low_ratio < 1 < high_ratio")
    return profile


def load_profile(path: Path) -> FarmProfile:
    """Read and validate the profile JSON at *path*."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProfileError(f"Farm profile not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ProfileError(f"Farm profile is not valid JSON: {exc}") from exc
    return parse_profile(data)
