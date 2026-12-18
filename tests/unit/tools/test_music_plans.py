"""Exercise the public composition plan rather than vendor-specific fields."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from local_operator.music.models import GenerateMusicParams


def test_inspiration_does_not_count_towards_kept_duration():
    sections = [
        {
            "kind": "keep",
            "source": {"request_id": "aud_one"},
            "range": {"start_ms": 0, "end_ms": 60000},
        },
        {
            "kind": "generate",
            "duration_ms": 120000,
            "lyrics": "[Verse]\nNew beginnings",
            "source": {"reference_id": "mref_sample"},
            "range": {"start_ms": 0, "end_ms": 30000},
            "condition_strength": "xhigh",
            "context_adherence": "medium",
        },
    ]
    plan = GenerateMusicParams.model_validate(dict(duration_ms=180000, sections=sections))
    assert plan.body()["sections"] == sections
    with pytest.raises(ValidationError):
        GenerateMusicParams.model_validate(dict(duration_ms=210000, sections=sections))


@pytest.mark.parametrize(
    "bad",
    [
        dict(prompt="   "),
        dict(duration_ms=3000.0, prompt="song"),
        dict(lyrics="a" * 201),
        dict(lyrics="a\n" * 30),
        dict(lyrics="a", duration_ms=120001),
        dict(prompt="organ", styles=["s"] * 50),
        dict(prompt="organ", instrumental=True, styles=["jazz"]),
        dict(sections=[dict(kind="generate", duration_ms=3000)] * 31, duration_ms=93000),
        dict(sections=[dict(kind="generate", duration_ms=3000, condition_strength="low")]),
    ],
)
def test_reject_before_quote(bad):
    with pytest.raises(ValidationError):
        GenerateMusicParams.model_validate({"duration_ms": 3000, **bad})


def test_estimate_is_not_a_charge_and_public_track_can_be_reused():
    from local_operator.music.digest import job_text

    result = job_text(
        {
            "job": "j",
            "state": "completed",
            "cancellation_requested": True,
            "tracks": [
                dict(
                    id="aud_song",
                    settled=True,
                    status="COMPLETED",
                    cost=dict(basis="estimated", amount_usd=0.25),
                )
            ],
            "artifacts": [dict(track_id="aud_song", digest="demo", duration_s=10.321)],
        }
    )
    assert "request_id=aud_song" in result and "10321 ms" in result
    assert "Total billed: unknown" in result and "was charged" not in result


@pytest.mark.parametrize(
    "bad",
    [
        {"source": {"request_id": "aud_one", "reference_id": "mref_two"}},
        {"source": {"request_id": "https://not.local/track"}},
        {"source": {"request_id": "aud_one"}, "range": None},
        {"range": {"start_ms": 15, "end_ms": 64}},
        {"range": {"start_ms": 0, "end_ms": 30001}},
        {"range": {"start_ms": 0.5, "end_ms": 1000}},
        {"negative_styles": ["melodic"] * 51},
        {"lyrics": "a" * 201},
    ],
)
def test_section_source_and_chunk_limits(bad):
    section = dict(
        kind="generate",
        duration_ms=3000,
        source={"request_id": "aud_one"},
        range={"start_ms": 0, "end_ms": 50},
    )
    with pytest.raises(ValidationError):
        GenerateMusicParams.model_validate(dict(duration_ms=3000, sections=[{**section, **bad}]))


def test_batch_price_rounds_each_purchase_before_adding_and_exposes_tariff():
    from local_operator.music.digest import models_text, started_text

    capabilities = {
        "models": [
            {
                "id": "radient/music",
                "enabled": True,
                "operations": {"upload_reference": True},
                "pricing": {"unit": "millisecond", "unit_price_usd": 0.0000025},
                "upload_pricing": {
                    "price_version": "music-upload-measured-ms-v1",
                    "unit": "millisecond",
                    "unit_price_usd": 0.0000025,
                    "min_ms": 10000,
                    "max_ms": 30000,
                    "copyright_fraction": 0.5,
                },
            }
        ]
    }
    assert "$0.015006" in started_text("j", {"duration_ms": 3001, "variations": 2}, capabilities)
    text = models_text(capabilities)
    assert "music-upload-measured-ms-v1" in text and "50%" in text
