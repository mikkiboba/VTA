#!/usr/bin/env python3
"""Lightweight consistency tests for sweep_os_tiles.py (no VTA simulator required)."""

from types import SimpleNamespace

from sweep_os_tiles import divisors, dominates, search_tiles


def opts(**kw):
    d = dict(height=14, width=14, cin=512, cout=512, pw_mode="auto",
             inp_kib=32, wgt_kib=256, acc_kib=128, uop_depth=8192,
             dw_shift=3, pw_shift=5, zdw=-5, zout=11,
             bandwidth=8, dma_overhead=0, insn_overhead=0)
    d.update(kw)
    return SimpleNamespace(**d)


def main():
    assert divisors(14) == [1, 2, 7, 14]
    result, rejected = search_tiles(opts())
    assert len(result) == 13 and len(rejected) == 3
    winner = result[0]
    assert (winner["tile_h"], winner["tile_w"]) == (7, 7)
    assert winner["dram_bytes"] == 2_123_528
    assert winner["instructions"] == 1_311
    assert winner["dma_calls"] == 394
    assert all(not dominates(c, winner) for c in result)
    assert all(dominates(winner, c) for c in result[1:])
    # The Pareto result should not depend on the assumed additive penalties.
    for params in (dict(dma_overhead=500), dict(insn_overhead=300),
                   dict(bandwidth=64, dma_overhead=1000, insn_overhead=100)):
        alt, _ = search_tiles(opts(**params))
        assert (alt[0]["tile_h"], alt[0]["tile_w"]) == (7, 7)
        assert min(alt, key=lambda x: x["proxy_cycles"])["tile_h"] == 7
        assert min(alt, key=lambda x: x["proxy_cycles"])["tile_w"] == 7
    print("PASS: 13 feasible tilings, 3 rejected; 7x7 dominates in this restricted search")
    print("PASS: exact assembly payload, DMA, and instruction counts")
    print("PASS: result stable under tested nonnegative additive overhead assumptions")


if __name__ == "__main__":
    main()
