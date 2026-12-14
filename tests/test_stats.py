"""Unit test for paired evaluation statistics."""
from scripts.analysis.stats import paired_stats


def test_paired_stats_aligns_seeds_and_direction():
    a = {1001: {"delay_paper": 10.0}, 1002: {"delay_paper": 12.0},
         1003: {"delay_paper": 14.0}}
    b = {1001: {"delay_paper": 9.0}, 1002: {"delay_paper": 11.0},
         1003: {"delay_paper": 13.0}}
    r = paired_stats(a, b, "delay_paper", n_boot=200)
    assert r["n"] == 3
    assert r["mean_diff"] == -1.0
    assert r["relative_pct"] < 0
    assert r["better"] == 3 and r["worse"] == 0
    assert r["ci95_low"] <= -1.0 <= r["ci95_high"]


def test_throughput_direction_is_higher_is_better():
    a = {1001: {"throughput_veh_h": 1000.0},
         1002: {"throughput_veh_h": 1100.0},
         1003: {"throughput_veh_h": 1200.0}}
    b = {1001: {"throughput_veh_h": 1100.0},
         1002: {"throughput_veh_h": 1200.0},
         1003: {"throughput_veh_h": 1300.0}}
    r = paired_stats(a, b, "throughput_veh_h", n_boot=200)
    assert r["better"] == 3 and r["worse"] == 0
    assert r["higher_is_better"] is True


def test_seed_unit_aggregates_per_file():
    # (file_index=training seed, eval seed) -> episode rows
    a = {(0, 1001): {"att": 10.0}, (0, 1002): {"att": 12.0},
         (1, 1001): {"att": 20.0}, (1, 1002): {"att": 22.0}}
    b = {(0, 1001): {"att": 9.0}, (0, 1002): {"att": 11.0},
         (1, 1001): {"att": 19.0}, (1, 1002): {"att": 21.0}}
    r = paired_stats(a, b, "att", n_boot=200, unit="seed")
    assert r["n"] == 2
    assert r["mean_a"] == 16.0
    assert r["mean_b"] == 15.0
