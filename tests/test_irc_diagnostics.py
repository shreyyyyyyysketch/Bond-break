"""Unit tests for backend.chem.irc_diagnostics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.chem.irc_diagnostics import (
    analyze_energy_sanity,
    analyze_irc_smoothness,
    analyze_trajectory_bonds,
    classify_validation_tier,
    parse_xyz_trajectory,
)


def _format_xyz(symbols: list[str], frames: list[np.ndarray], comments: list[str]) -> str:
    blocks: list[str] = []
    for pos, comment in zip(frames, comments):
        lines = [str(len(symbols)), comment]
        for sym, (x, y, z) in zip(symbols, pos):
            lines.append(f"{sym} {x:.6f} {y:.6f} {z:.6f}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks) + "\n"


def _make_c6_ring_opening_frames(
    *,
    c1_c4_distances: list[float],
    competing_c2_c5_distances: list[float] | None = None,
) -> tuple[list[str], list[np.ndarray]]:
    """Build a synthetic 6-bare-carbon (C6) geometry opening edge (0, 3) and optionally (1, 4)."""
    symbols = ["C"] * 6
    frames: list[np.ndarray] = []
    for idx, d03 in enumerate(c1_c4_distances):
        d14 = (
            competing_c2_c5_distances[idx]
            if competing_c2_c5_distances is not None
            else 1.49
        )
        # Keep non-reacting ring edges fixed near ~1.49 Å while cleanly stretching (0, 3)
        # along x and (1, 4) along x in a separate z plane so unrelated pair distances stay steady.
        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 1.49, 0.0],
                [0.0, 2.98, 0.0],
                [d03, 0.0, 0.0],
                [d14, 1.49, 0.0],
                [1.49, 2.98, 0.0],
            ],
            dtype=float,
        )
        # Place C5 at a fixed distance from C3/C4? Actually move C3/C4 with a rigid pair so only
        # (0, 3) and optionally (1, 4) stretch; put C2 and C5 well separated along y to avoid accidental coupling.
        coords[2] = np.array([0.0, 4.00, 0.0])
        coords[5] = np.array([0.0, 5.49, 0.0])
        frames.append(coords)
    return symbols, frames


def _make_c3h6_oscillating_frames() -> tuple[list[str], list[np.ndarray], list[float]]:
    """Build a synthetic C3H6 (9 atoms) trajectory with C-C ~1.44-1.50 Å and oscillating H atoms."""
    symbols = ["C", "C", "C", "H", "H", "H", "H", "H", "H"]
    cc_lengths = [1.44, 1.46, 1.48, 1.50, 1.49, 1.47, 1.45]
    # Monotonic drop down to -78.669 kcal/mol with huge jump
    energies = [0.0, -5.0, -15.0, -28.0, -45.0, -62.0, -78.669]
    frames: list[np.ndarray] = []
    for k, d_cc in enumerate(cc_lengths):
        h_tri = d_cc * math.sqrt(3.0) / 2.0
        c0 = np.array([0.0, 0.0, 0.0])
        c1 = np.array([d_cc, 0.0, 0.0])
        c2 = np.array([0.5 * d_cc, h_tri, 0.0])
        # Oscillating H coordinates flipping sign every frame (~0.32 Å reversal).
        osc = 0.28 if (k % 2 == 0) else -0.28
        h_coords = np.array(
            [
                c0 + np.array([-0.55, -0.55, 0.72 + osc]),
                c0 + np.array([-0.55, -0.55, -0.72 - osc]),
                c1 + np.array([0.55, -0.55, 0.72 - osc]),
                c1 + np.array([0.55, -0.55, -0.72 + osc]),
                c2 + np.array([0.0, 0.76, 0.72 + osc]),
                c2 + np.array([0.0, 0.76, -0.72 - osc]),
            ],
            dtype=float,
        )
        frames.append(np.vstack([c0, c1, c2, h_coords]))
    return symbols, frames, energies


def test_parse_xyz_trajectory_energy_variants() -> None:
    symbols = ["C", "C"]
    frames = [
        np.array([[0.0, 0.0, 0.0], [1.49, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [1.99, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.63, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.70, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.75, 0.0, 0.0]]),
    ]
    comments = [
        "frame 0 E=0.0 kcal/mol",
        "TS energy = 12.9",
        "prod -14.4 kcal/mol",
        "no energy here step 3",
        "-1.25e-1 eV",
    ]
    xyz = _format_xyz(symbols, frames, comments)
    parsed_syms, parsed_frames, parsed_energies = parse_xyz_trajectory(xyz)

    assert parsed_syms == ["C", "C"]
    assert len(parsed_frames) == 5
    assert np.allclose(parsed_frames[1], frames[1])
    assert parsed_energies == pytest.approx([0.0, 12.9, -14.4, 0.0, -0.125])


def test_parse_xyz_trajectory_errors_and_empty() -> None:
    assert parse_xyz_trajectory("   \n\t\n") == ([], [], [])
    with pytest.raises(ValueError, match="Truncated"):
        parse_xyz_trajectory("2\ncomment\nC 0 0 0\n")
    with pytest.raises(ValueError, match="Inconsistent atom count"):
        parse_xyz_trajectory("1\nc0\nC 0 0 0\n2\nc1\nC 0 0 0\nC 1 0 0\n")


def test_c6_single_edge_opening_and_coupled_mode() -> None:
    c1_c4 = [1.49, 1.72, 1.99, 2.31, 2.63]
    # Single-edge opening: (0, 3) opens by 1.14 Å while (1, 4) stays fixed at 1.49 Å.
    symbols, frames = _make_c6_ring_opening_frames(c1_c4_distances=c1_c4)
    energies = [0.0, 7.2, 12.9, -1.2, -14.4]

    xyz_text = _format_xyz(
        symbols,
        frames,
        [f"frame {k} E={e:.3f} kcal/mol" for k, e in enumerate(energies)],
    )
    p_syms, p_frames, p_energies = parse_xyz_trajectory(xyz_text)
    assert p_syms == symbols
    assert p_energies == pytest.approx(energies)

    bond_diag = analyze_trajectory_bonds(p_syms, p_frames, reacting_bonds=[(0, 3)])
    assert bond_diag["no_bond_change"] is False
    assert bond_diag["primary_bond"] is not None
    assert bond_diag["primary_bond"]["i"] == 0
    assert bond_diag["primary_bond"]["j"] == 3
    assert bond_diag["primary_bond"]["symbols"] == ["C", "C"]
    assert bond_diag["primary_bond"]["r_start_ang"] == pytest.approx(1.49, abs=1e-3)
    assert bond_diag["primary_bond"]["r_ts_ang"] == pytest.approx(1.99, abs=1e-3)
    assert bond_diag["primary_bond"]["r_end_ang"] == pytest.approx(2.63, abs=1e-3)
    assert bond_diag["primary_bond"]["delta_r_ang"] == pytest.approx(1.14, abs=1e-3)
    assert bond_diag["max_delta_r_ang"] == pytest.approx(1.14, abs=1e-3)
    for t_key in ("1.8", "2.0", "2.2"):
        assert bond_diag["threshold_sensitivity"][t_key]["any_change"] is True
        assert any(b["i"] == 0 and b["j"] == 3 for b in bond_diag["threshold_sensitivity"][t_key]["broken"])
    assert bond_diag["coupled_modes"] == []

    # Smooth energy sanity for Ea=12.9, ΔE=-14.4 (Wait: step 12.9 -> -1.2 is 14.1 > 12.0!).
    e_diag_stepped = analyze_energy_sanity(p_energies, p_energies)
    assert e_diag_stepped["unphysical_energy"] is True
    assert "stepped_energy_jump" in e_diag_stepped["flags"]
    assert e_diag_stepped["non_monotone_energy_jumps"] >= 1
    assert e_diag_stepped["delta_e_gas_kcal"] == pytest.approx(-14.4, abs=1e-3)

    # Smooth interpolated C6 profile (step jumps <= 12.0 kcal/mol) passes energy sanity.
    smooth_energies = [0.0, 6.5, 12.9, 3.8, -5.3, -14.4]
    e_diag_ok = analyze_energy_sanity(smooth_energies, smooth_energies)
    assert e_diag_ok["unphysical_energy"] is False
    assert e_diag_ok["reference_mismatch"] is False
    assert e_diag_ok["reference_consistent"] is True

    # Competing edge (1, 4) stretching by 1.03 Å (within 0.15 Å of primary 1.14 Å) populates coupled_modes.
    competing = [1.49, 1.70, 1.94, 2.23, 2.52]
    c_syms, c_frames = _make_c6_ring_opening_frames(
        c1_c4_distances=c1_c4,
        competing_c2_c5_distances=competing,
    )
    comp_diag = analyze_trajectory_bonds(c_syms, c_frames, coupled_delta_ang=0.15)
    assert comp_diag["no_bond_change"] is False
    coupled_pairs = {(m["i"], m["j"]) for m in comp_diag["coupled_modes"]}
    assert (1, 4) in coupled_pairs
    rec_14 = next(m for m in comp_diag["coupled_modes"] if (m["i"], m["j"]) == (1, 4))
    assert rec_14["label"] == "C1-C4"
    assert rec_14["delta_r_ang"] == pytest.approx(1.03, abs=1e-3)

    # Check zig-zag detection on C6 with reversed step
    zz_frames = list(frames)
    zz_frames.insert(3, frames[1].copy())
    zz_energies = [0.0, 7.2, 12.9, 7.2, -1.2, -14.4]
    smooth_diag = analyze_irc_smoothness(symbols, zz_frames, zz_energies, ts_frame_index=2)
    assert smooth_diag["zigzag_frame_count"] >= 1
    assert smooth_diag["is_smooth"] is False
    assert len(smooth_diag["zigzag_pairs"]) == smooth_diag["zigzag_frame_count"]


def test_c3h6_no_bond_change_unphysical_oscillating_quarantine() -> None:
    symbols, frames, energies = _make_c3h6_oscillating_frames()

    bond_diag = analyze_trajectory_bonds(symbols, frames, reacting_bonds=[(0, 1)])
    assert bond_diag["no_bond_change"] is True
    assert bond_diag["fragment_count_start"] == 1
    assert bond_diag["fragment_count_end"] == 1
    assert bond_diag["fragment_count_delta"] == 0
    assert bond_diag["max_delta_r_ang"] == pytest.approx(0.06, abs=1e-3)
    for t_key in ("1.8", "2.0", "2.2"):
        assert bond_diag["threshold_sensitivity"][t_key]["any_change"] is False

    energy_diag = analyze_energy_sanity(
        energies,
        energies,
        fragment_count_delta=bond_diag["fragment_count_delta"],
    )
    assert energy_diag["unphysical_energy"] is True
    assert energy_diag["delta_e_gas_kcal"] == pytest.approx(-78.669, abs=1e-3)
    assert "unphysical_energy" in energy_diag["flags"]
    assert "stepped_energy_jump" in energy_diag["flags"]

    smooth_diag = analyze_irc_smoothness(
        symbols,
        frames,
        energies,
        ts_frame_index=0,
    )
    assert smooth_diag["is_smooth"] is False
    assert smooth_diag["h_oscillation_ang"] > 0.20
    assert smooth_diag["zigzag_frame_count"] >= 1

    tier = classify_validation_tier(
        no_bond_change=bond_diag["no_bond_change"],
        unphysical_energy=energy_diag["unphysical_energy"],
        reference_mismatch=energy_diag["reference_mismatch"],
        is_smooth=smooth_diag["is_smooth"],
        verified_ts=True,
        ep_verified=True,
    )
    assert tier == "quarantine_fail"


def test_threshold_sensitivity_18_20_22() -> None:
    symbols = ["C", "C"]
    # Bond ends at 1.95 Å: crosses 1.8 Å, does NOT cross 2.0 Å or 2.2 Å.
    frames_195 = [
        np.array([[0.0, 0.0, 0.0], [1.50, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [1.82, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [1.95, 0.0, 0.0]]),
    ]
    diag_195 = analyze_trajectory_bonds(symbols, frames_195, thresholds_ang=(1.8, 2.0, 2.2))
    assert diag_195["threshold_sensitivity"]["1.8"]["any_change"] is True
    assert diag_195["threshold_sensitivity"]["2.0"]["any_change"] is False
    assert diag_195["threshold_sensitivity"]["2.2"]["any_change"] is False
    assert diag_195["no_bond_change"] is False

    # Bond ends at 2.10 Å: crosses 1.8 and 2.0, NOT 2.2.
    frames_210 = [
        np.array([[0.0, 0.0, 0.0], [1.50, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [1.90, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.10, 0.0, 0.0]]),
    ]
    diag_210 = analyze_trajectory_bonds(symbols, frames_210, thresholds_ang=(1.8, 2.0, 2.2))
    assert diag_210["threshold_sensitivity"]["1.8"]["any_change"] is True
    assert diag_210["threshold_sensitivity"]["2.0"]["any_change"] is True
    assert diag_210["threshold_sensitivity"]["2.2"]["any_change"] is False


def test_h_transfer_reacting_bonds_not_falsely_quarantined() -> None:
    # Proton transfer O0-H2 + O1 -> O0 + H2-O1 where heavy O0-O1 stays constant at 2.60 Å.
    symbols = ["O", "O", "H"]
    frames = [
        np.array([[0.0, 0.0, 0.0], [2.60, 0.0, 0.0], [0.97, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.60, 0.0, 0.0], [1.30, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.60, 0.0, 0.0], [1.63, 0.0, 0.0]]),
    ]
    diag = analyze_trajectory_bonds(
        symbols,
        frames,
        reacting_bonds=[(0, 2), (1, 2)],
    )
    assert diag["no_bond_change"] is False
    assert len(diag["broken_bonds"]) == 1
    assert len(diag["formed_bonds"]) == 1


def test_energy_reference_mismatch_checks() -> None:
    gas = [0.0, 8.0, 12.0, 2.0, -6.0]
    solv = [0.0, 7.5, 11.0, 1.5, -7.0]

    # Gas solvent with gas_only mode is consistent.
    ok_gas = analyze_energy_sanity(gas, gas, solvent="gas", solvation_mode="gas_only")
    assert ok_gas["reference_mismatch"] is False
    assert ok_gas["reference_consistent"] is True

    # Water requested while solvation_mode stays gas_only -> mismatch.
    bad_solv = analyze_energy_sanity(gas, solv, solvent="water", solvation_mode="gas_only")
    assert bad_solv["reference_mismatch"] is True
    assert bad_solv["reference_consistent"] is False
    assert "reference_mismatch" in bad_solv["flags"]

    # Water with implicit_cpcm is consistent.
    ok_solv = analyze_energy_sanity(gas, solv, solvent="water", solvation_mode="implicit_cpcm")
    assert ok_solv["reference_mismatch"] is False

    # Charge mismatch.
    bad_chg = analyze_energy_sanity(gas, solv, charge_r=0, charge_ts=-1, charge_p=0)
    assert bad_chg["reference_mismatch"] is True

    # Multiplicity mismatch.
    bad_mult = analyze_energy_sanity(gas, solv, mult_r=1, mult_ts=3, mult_p=1)
    assert bad_mult["reference_mismatch"] is True

    # Array length mismatch.
    bad_len = analyze_energy_sanity(gas, solv[:-1])
    assert bad_len["reference_mismatch"] is True

    # Non-finite value triggers unphysical_energy.
    bad_nan = analyze_energy_sanity([0.0, float("nan"), -1.0], [0.0, 1.0, -1.0])
    assert bad_nan["unphysical_energy"] is True


def test_imag_mode_alignment_and_branch_monotonicity() -> None:
    symbols = ["C", "C"]
    frames = [
        np.array([[0.0, 0.0, 0.0], [1.50, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [1.75, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.00, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.25, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.50, 0.0, 0.0]]),
    ]
    imag_mode = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    smooth = analyze_irc_smoothness(
        symbols,
        frames,
        energies_kcal=[0.0, 5.0, 10.0, 4.0, -2.0],
        ts_frame_index=2,
        imag_mode_cart=imag_mode,
    )
    assert smooth["is_smooth"] is True
    assert smooth["imag_mode_alignment"] == pytest.approx(1.0, abs=1e-4)
    assert smooth["branch_non_monotone_steps"] == 0

    uphill = analyze_irc_smoothness(
        symbols,
        frames,
        energies_kcal=[0.0, 6.0, 10.0, 4.0, 5.5],
        ts_frame_index=2,
    )
    assert uphill["branch_non_monotone_steps"] == 1
    assert uphill["is_smooth"] is False


@pytest.mark.parametrize(
    ("no_bond_change", "unphysical_energy", "reference_mismatch"),
    [
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, False),
        (True, True, True),
    ],
)
def test_classify_validation_tier_always_quarantines_fatal_flags(
    no_bond_change: bool,
    unphysical_energy: bool,
    reference_mismatch: bool,
) -> None:
    for verified_ts in (False, True):
        for ep_verified in (False, True):
            for is_barrierless in (False, True):
                for is_smooth in (False, True):
                    tier = classify_validation_tier(
                        no_bond_change=no_bond_change,
                        unphysical_energy=unphysical_energy,
                        reference_mismatch=reference_mismatch,
                        is_smooth=is_smooth,
                        verified_ts=verified_ts,
                        ep_verified=ep_verified,
                        is_barrierless=is_barrierless,
                        mismatch_reason=None,
                    )
                    assert tier == "quarantine_fail"


def test_classify_validation_tier_clean_and_ambiguous() -> None:
    assert (
        classify_validation_tier(verified_ts=True, ep_verified=True, is_smooth=True)
        == "clean_pass"
    )
    assert (
        classify_validation_tier(is_barrierless=True, ep_verified=True, is_smooth=True)
        == "clean_pass"
    )
    assert (
        classify_validation_tier(verified_ts=True, ep_verified=True, is_smooth=False)
        == "ambiguous_edge"
    )
    assert (
        classify_validation_tier(
            verified_ts=True,
            ep_verified=False,
            mismatch_reason="valence_perception_ambiguity",
        )
        == "ambiguous_edge"
    )
    assert (
        classify_validation_tier(
            verified_ts=True,
            ep_verified=True,
            mismatch_reason="competing_edge_stretch",
            coupled_modes_count=1,
        )
        == "ambiguous_edge"
    )


def test_solvated_high_gas_de_not_quarantined_when_solv_ok() -> None:
    # Mirrors acoh_barrierless in water: ΔE_gas = -57.61, ΔE_solv = -40.41, smooth steps.
    gas = [0.0, -10.0, -20.0, -30.0, -40.0, -49.0, -57.61]
    solv = [0.0, -6.5, -13.5, -20.0, -27.0, -33.5, -40.41]

    res = analyze_energy_sanity(
        gas,
        solv,
        solvent="water",
        solvation_mode="delta_solvation",
        fragment_count_delta=0,
    )
    assert res["unphysical_energy"] is False
    assert res["reference_mismatch"] is False
    assert any("high_gas_de_info" in w for w in res["warnings"])

    # If ΔE_solv itself exceeds limit, still quarantine.
    solv_bad = [0.0, -10.0, -20.0, -30.0, -40.0, -50.0, -58.0]
    res_bad = analyze_energy_sanity(
        gas,
        solv_bad,
        solvent="water",
        solvation_mode="delta_solvation",
        fragment_count_delta=0,
    )
    assert res_bad["unphysical_energy"] is True
    assert "unphysical_energy" in res_bad["flags"]


def test_exclude_reacting_from_coupled_modes() -> None:
    c1_c4 = [1.49, 1.72, 1.99, 2.31, 2.63]
    competing = [1.49, 1.70, 1.94, 2.23, 2.52]
    symbols, frames = _make_c6_ring_opening_frames(
        c1_c4_distances=c1_c4,
        competing_c2_c5_distances=competing,
    )
    # Default includes non-primary reacting edge (1, 4).
    diag_inc = analyze_trajectory_bonds(
        symbols,
        frames,
        reacting_bonds=[(0, 3), (1, 4)],
        coupled_delta_ang=0.15,
    )
    assert {(m["i"], m["j"]) for m in diag_inc["coupled_modes"]} == {(1, 4)}

    # With exclude_reacting_from_coupled=True, intentional reacting edge (1, 4) is filtered out.
    diag_exc = analyze_trajectory_bonds(
        symbols,
        frames,
        reacting_bonds=[(0, 3), (1, 4)],
        coupled_delta_ang=0.15,
        exclude_reacting_from_coupled=True,
    )
    assert diag_exc["coupled_modes"] == []


def test_barrierless_smoothness_and_noise_tolerance() -> None:
    symbols = ["C", "C"]
    frames = [
        np.array([[0.0, 0.0, 0.0], [1.50, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [1.75, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.00, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.25, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.50, 0.0, 0.0]]),
    ]
    # Monotonic downhill scan with tiny +0.03 kcal/mol numerical noise.
    energies = [0.0, -10.0, -9.97, -25.0, -40.41]
    res = analyze_irc_smoothness(
        symbols,
        frames,
        energies,
        ts_frame_index=4,
        is_barrierless=True,
    )
    assert res["branch_non_monotone_steps"] == 0
    assert res["is_smooth"] is True

    # Real uphill bump (> 0.05 kcal/mol) is still counted on barrierless scan.
    bumpy = [0.0, -10.0, -9.5, -25.0, -40.41]
    res_bumpy = analyze_irc_smoothness(
        symbols,
        frames,
        bumpy,
        ts_frame_index=4,
        is_barrierless=True,
    )
    assert res_bumpy["branch_non_monotone_steps"] == 1
    assert res_bumpy["is_smooth"] is False
