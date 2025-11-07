from pathlib import Path

import pytest

from src.utils.dataset_generator import GroundTruthGenerator


@pytest.mark.unit
def test_generate_broll_manifest(tmp_path: Path) -> None:
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    (videos_dir / "city_aerial.mp4").write_text("stub")

    generator = GroundTruthGenerator(
        videos_dir=str(videos_dir), output_dir=str(tmp_path / "datasets")
    )
    manifest = generator.generate_broll_manifest(num_queries=3)

    assert manifest["metadata"]["total_queries"] == 3
    # When at least one pilot video exists we should register it in the manifest.
    assert manifest["videos"]
    assert manifest["queries"]
    assert manifest["queries"][0]["positives"]


@pytest.mark.unit
def test_generate_director_annotations(tmp_path: Path) -> None:
    generator = GroundTruthGenerator(
        videos_dir=str(tmp_path / "videos"),
        output_dir=str(tmp_path / "datasets"),
    )

    annotations = generator.generate_director_annotations()

    expected_keys = {"incidents", "climax", "resolution", "tension", "pace", "shots", "emphasis"}
    assert expected_keys.issubset(annotations.keys())
    # Ensure each annotation type contains data for downstream evaluators.
    assert annotations["incidents"]
    assert annotations["shots"]
