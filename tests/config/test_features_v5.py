"""Tests for src/config/features_v5.py dataclasses."""

from dataclasses import asdict

import pytest

from src.config.features_v5 import V5Configuration, get_v5_config


def test_get_v5_config_returns_new_instances():
    config_a = get_v5_config()
    config_b = get_v5_config()

    assert config_a is not config_b
    assert config_a.auto_caption is not config_b.auto_caption


def test_v5_configuration_defaults():
    config = get_v5_config()
    data = asdict(config)

    assert data["auto_caption"]["enabled"] is True
    assert data["fairlight"]["default_preset"] == "YouTube"
    assert "youtube" in data["export_queue"]["platforms"]
    assert data["quality_analyzer"]["min_score"] == pytest.approx(80.0)
