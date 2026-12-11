"""Turning diarization turns into speaker regions: pure, so always run."""

from thairepair.speakers import MIN_TURN_S, Turn, plan_regions


def _tiles(regions: list[Turn], duration: float) -> bool:
    """Whether ``regions`` cover ``[0, duration]`` end to end with no gap."""
    edges = [regions[0].start] + [r.end for r in regions]
    joins = all(a.end == b.start for a, b in zip(regions, regions[1:]))
    return edges[0] == 0.0 and edges[-1] == duration and joins


def test_no_turns_means_nothing_to_label() -> None:
    assert plan_regions([], 60.0) == []


def test_regions_tile_the_recording_even_where_no_turn_was_found() -> None:
    """Speech the diarizer missed (0-5 s, 40-60 s) must still be transcribed."""
    turns = [Turn(5.0, 20.0, 7), Turn(22.0, 40.0, 3)]
    regions = plan_regions(turns, 60.0)
    assert _tiles(regions, 60.0)
    assert regions == [Turn(0.0, 21.0, 1), Turn(21.0, 60.0, 2)]


def test_a_change_of_speaker_is_cut_mid_gap() -> None:
    regions = plan_regions([Turn(0.0, 8.0, 0), Turn(9.0, 17.0, 1)], 17.0)
    assert regions[0].end == 8.5


def test_overlap_is_cut_where_the_newcomer_starts() -> None:
    regions = plan_regions([Turn(0.0, 10.0, 0), Turn(8.0, 17.0, 1)], 17.0)
    assert regions == [Turn(0.0, 8.0, 1), Turn(8.0, 17.0, 2)]


def test_same_speaker_turns_merge_across_a_pause() -> None:
    turns = [Turn(0.0, 5.0, 4), Turn(6.0, 12.0, 4), Turn(13.0, 20.0, 9)]
    assert [r.speaker for r in plan_regions(turns, 20.0)] == [1, 2]


def test_a_blip_is_absorbed_into_its_neighbours() -> None:
    """A 0.3 s flip, as the diarizer produced at 42.7-43.0 s on the test meeting."""
    turns = [Turn(36.5, 42.1, 1), Turn(42.7, 43.0, 1), Turn(43.0, 50.0, 0), Turn(50.5, 52.0, 0)]
    blip = Turn(20.0, 20.0 + MIN_TURN_S / 3, 5)
    regions = plan_regions([*turns, blip], 55.0)
    assert [r.speaker for r in regions] == [1, 2]
    assert _tiles(regions, 55.0)


def test_only_blips_are_still_labelled() -> None:
    """With nothing substantial to absorb them, the blips are what there is."""
    regions = plan_regions([Turn(1.0, 1.5, 0), Turn(3.0, 3.4, 1)], 5.0)
    assert [r.speaker for r in regions] == [1, 2]
    assert _tiles(regions, 5.0)


def test_speakers_are_numbered_by_first_appearance() -> None:
    turns = [Turn(0, 5, 2), Turn(6, 10, 0), Turn(11, 15, 2), Turn(16, 20, 1)]
    assert [r.speaker for r in plan_regions(turns, 20.0)] == [1, 2, 1, 3]


def test_turns_arriving_out_of_order_are_sorted() -> None:
    turns = [Turn(10.0, 20.0, 1), Turn(0.0, 9.0, 0)]
    assert [r.speaker for r in plan_regions(turns, 20.0)] == [1, 2]


def test_a_turn_past_the_end_is_clamped() -> None:
    regions = plan_regions([Turn(0.0, 5.0, 0), Turn(6.0, 99.0, 1)], 30.0)
    assert regions[-1].end == 30.0
    assert all(r.end > r.start for r in regions)
