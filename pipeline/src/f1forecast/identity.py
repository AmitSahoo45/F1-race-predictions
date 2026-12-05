"""Canonical identifiers without inventing missing observed affiliations."""

from __future__ import annotations

_TEAM_ALIASES = {
    "alpine_f1_team": "alpine",
    "cadillac_f1_team": "cadillac",
    "red_bull": "red_bull_racing",
}


def canonical_team_id(value: object, season: int | None = None) -> str | None:
    """Normalize source names while keeping season-specific team brands distinct.

    Jolpica constructor labels (Red Bull, Alpine F1 Team, Cadillac F1 Team,
    RB F1 Team, Sauber) coexist with FastF1/mirror labels (Red Bull Racing,
    Alpine, Cadillac, Racing Bulls, Kick Sauber). Earlier RB/AlphaTauri/Sauber
    identities remain separate across regulation/brand boundaries. Non-string
    values and textual null placeholders supply no team evidence.
    """
    if not isinstance(value, str):
        return None
    normalized = "_".join(value.strip().lower().split())
    if normalized in {"", "none", "nan", "null", "<na>"}:
        return None
    if normalized in _TEAM_ALIASES:
        return _TEAM_ALIASES[normalized]
    if season is not None and season >= 2025 and normalized == "rb_f1_team":
        return "racing_bulls"
    if season == 2024 and normalized == "rb_f1_team":
        return "rb"
    if season in (2024, 2025) and normalized == "sauber":
        return "kick_sauber"
    return normalized
