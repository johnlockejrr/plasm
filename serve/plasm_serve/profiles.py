"""Per-model default sampling sets and request-level overrides."""

from __future__ import annotations

import json
import os
import re
from dataclasses import fields
from typing import Any, Mapping

from .sampler import SamplingParams

_FIELDS = {f.name for f in fields(SamplingParams)}
_BUNDLED = os.path.join(os.path.dirname(__file__), "profiles.json")


def load_profiles(path: str | None = None) -> list[dict]:
    with open(path or _BUNDLED, "r", encoding="utf-8") as f:
        data = json.load(f)
    profiles = data["profiles"]
    for p in profiles:
        re.compile(p["match"])
        for mode, vals in p["modes"].items():
            unknown = set(vals) - _FIELDS
            if unknown:
                raise ValueError(f"profile {p['name']!r} mode {mode!r}: unknown fields {sorted(unknown)}")
            SamplingParams(**vals).validate()
        if p["default_mode"] not in p["modes"]:
            raise ValueError(f"profile {p['name']!r}: default_mode not in modes")
    return profiles


def find_profile(model: str, profiles: list[dict]) -> dict:
    for p in profiles:
        if re.search(p["match"], model or "", re.IGNORECASE):
            return p
    raise LookupError("no profile matches (add a catch-all)")


def resolve(
    model: str,
    thinking: bool | None,
    overrides: Mapping[str, Any] | None = None,
    profiles: list[dict] | None = None,
) -> tuple[SamplingParams, str, str]:
    """Return (params, profile name, mode name).

    ``thinking`` is True/False when the request says so (OpenAI
    ``chat_template_kwargs.enable_thinking``, Anthropic ``thinking``), or None
    to use the profile's default mode.  Fields in ``overrides`` that are not
    None replace the profile's values.
    """
    profiles = profiles if profiles is not None else load_profiles()
    prof = find_profile(model, profiles)
    mode = prof["default_mode"] if thinking is None else ("thinking" if thinking else "non_thinking")
    vals = dict(prof["modes"][mode])
    for k, v in (overrides or {}).items():
        if k not in _FIELDS:
            raise ValueError(f"unknown sampling field {k!r}")
        if v is not None:
            vals[k] = v
    return SamplingParams(**vals).validate(), prof["name"], mode
