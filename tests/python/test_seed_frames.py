import os
import tempfile

import numpy as np
from ase import Atoms
from ase.io import read, write

from deal import DataConfig, DEALConfig, SGPConfig, DEAL
from deal.cli import _run_incremental_cli
from deal.restart import read_restart

TRAJ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "traj.xyz")


def _deal(prefix, sgp=None, **deal_kwargs):
    deal_cfg = DEALConfig(mask=False, output_prefix=prefix, **deal_kwargs)
    return DEAL(DataConfig(files=TRAJ), deal_cfg, SGPConfig(cutoff=5, **(sgp or {})))


def _seed_file(tmp, n=2):
    """The first n frames selected by a run on the test trajectory."""
    first = _deal(os.path.join(tmp, "first"), threshold=0.15)
    first.run()
    seeds = read(os.path.join(tmp, "first_selected.xyz"), index=":")[:n]
    filename = os.path.join(tmp, "seeds.xyz")
    write(filename, seeds)
    return filename, n


def _targets(frames):
    return [np.atleast_1d(f.info["target_atoms"]).tolist() for f in frames]


def _seeding_rebuilds_the_gp(sgp=None):
    """Replaying a selected file gives the same GP and writes the seeds first."""
    with tempfile.TemporaryDirectory() as tmp:
        first = _deal(os.path.join(tmp, "first"), sgp=sgp, threshold=0.15)
        first.run()
        selected = read(os.path.join(tmp, "first_selected.xyz"), index=":")
        assert len(selected) > 1

        # nothing above this threshold: the GP is the seeded one (built in
        # one shot, while the first run factorized after every selection)
        seeded = _deal(
            os.path.join(tmp, "seeded"),
            sgp=sgp,
            threshold=1e6,
            seed_frames=os.path.join(tmp, "first_selected.xyz"),
        )
        seeded.run()

        for atoms in read(TRAJ, index=":"):
            np.testing.assert_allclose(
                seeded.model.predict_uncertainty(seeded.model.to_model_atoms(atoms)),
                first.model.predict_uncertainty(first.model.to_model_atoms(atoms)),
                atol=1e-8,
            )

        written = read(os.path.join(tmp, "seeded_selected.xyz"), index=":")
        assert len(written) == len(selected)
        assert all(f.info["deal_seed"] for f in written)
        assert _targets(written) == _targets(selected)
        # the seeds keep the provenance of the run that selected them
        assert [f.info["original_frame"] for f in written] == [
            f.info["original_frame"] for f in selected
        ]
        assert seeded.seed_count == len(selected)


def test_seeding_rebuilds_the_gp():
    _seeding_rebuilds_the_gp()


def test_seeding_rebuilds_the_full_gp():
    # SOR variance: full GP update with force labels (no local fast path)
    _seeding_rebuilds_the_gp(sgp={"variance_type": "SOR"})


def test_seed_frames_without_target_atoms():
    with tempfile.TemporaryDirectory() as tmp:
        frames = read(TRAJ, index=":2")
        seed_file = os.path.join(tmp, "structures.xyz")
        write(seed_file, frames)

        try:
            _deal(os.path.join(tmp, "error"), threshold=1e6, seed_frames=seed_file).run()
        except ValueError as err:
            assert "seed_without_target_atoms" in str(err)
            assert f"({sum(map(len, frames))} environments)" in str(err)
        else:
            raise AssertionError("seed frames without target_atoms did not raise")

        seeded = _deal(
            os.path.join(tmp, "all"),
            threshold=1e6,
            seed_frames=seed_file,
            seed_without_target_atoms=True,
        )
        seeded.run()
        written = read(os.path.join(tmp, "all_selected.xyz"), index=":")
        assert _targets(written) == [list(range(len(f))) for f in frames]
        # a seeded atom is known to the GP: no uncertainty left on it
        atoms = seeded.model.to_model_atoms(frames[0])
        assert np.max(seeded.model.predict_uncertainty(atoms)) < 1e-3


def test_seeds_are_not_counted_in_incremental_mode():
    with tempfile.TemporaryDirectory() as tmp:
        seed_file, n_seeds = _seed_file(tmp)

        prefix = os.path.join(tmp, "incremental")
        deal_dict = {
            "max_selected": 3,
            "max_iterations": 4,
            "mask": False,
            "output_prefix": prefix,
            "seed_frames": seed_file,
        }
        _run_incremental_cli(
            DataConfig(files=TRAJ),
            deal_dict,
            SGPConfig(cutoff=5),
            config={"data": {}, "deal": deal_dict, "sgp": {"cutoff": 5}},
            resume=None,
        )
        written = read(f"{prefix}_selected.xyz", index=":")
        seeds = [f for f in written if f.info.get("deal_seed")]
        new = [f for f in written if not f.info.get("deal_seed")]
        assert len(seeds) == n_seeds  # seeded once, not once per iteration
        assert written[:n_seeds] == seeds
        assert len(new) >= 3
        assert len({f.info["original_frame"] for f in new}) == len(new)


def test_restart_does_not_seed_twice():
    with tempfile.TemporaryDirectory() as tmp:
        seed_file, _ = _seed_file(tmp)

        def run(prefix, stop_at=(), resume=None):
            frames_seen = [0]

            def wall_time_reached(self, now):
                frames_seen[0] += 1
                return frames_seen[0] in stop_at

            original = DEAL._wall_time_reached
            DEAL._wall_time_reached = wall_time_reached
            try:
                deal_dict = {
                    "max_selected": 4,
                    "max_iterations": 4,
                    "mask": False,
                    "output_prefix": prefix,
                    "restart": True,
                    "wall_time": 1e6,
                    "seed_frames": seed_file,
                }
                _run_incremental_cli(
                    DataConfig(files=TRAJ, shuffle=True, seed=1),
                    deal_dict,
                    SGPConfig(cutoff=5),
                    config={"data": {}, "deal": deal_dict, "sgp": {"cutoff": 5}},
                    resume=resume,
                )
            finally:
                DEAL._wall_time_reached = original

        reference = os.path.join(tmp, "reference")
        run(reference)
        interrupted = os.path.join(tmp, "interrupted")
        run(interrupted, stop_at=(3,))
        state = read_restart(f"{interrupted}.restart")
        assert not state["finished"]
        run(interrupted, resume=state)
        assert read_restart(f"{interrupted}.restart")["finished"]

        ref = read(f"{reference}_selected.xyz", index=":")
        out = read(f"{interrupted}_selected.xyz", index=":")
        assert _targets(out) == _targets(ref)
        assert [bool(f.info.get("deal_seed")) for f in out] == [
            bool(f.info.get("deal_seed")) for f in ref
        ]


def test_seed_frame_validation():
    frame = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    for target_atoms, message in [
        (None, "no info"),
        (np.array([], dtype=int), "empty"),
        (np.array([1, 1]), "duplicates"),
        (np.array([2]), "outside"),
        (np.array([0.5]), "atom indices"),
    ]:
        frame.info.pop("target_atoms", None)
        if target_atoms is not None:
            frame.info["target_atoms"] = target_atoms
        try:
            DEAL._seed_target_atoms(frame, "1")
        except ValueError as err:
            assert message in str(err), (message, str(err))
        else:
            raise AssertionError(f"{target_atoms!r} did not raise")
    # a single index read back from extxyz is a scalar
    frame.info["target_atoms"] = 1
    assert DEAL._seed_target_atoms(frame, "1") == [1]


if __name__ == "__main__":
    test_seed_frame_validation()
    test_seeding_rebuilds_the_gp()
    test_seeding_rebuilds_the_full_gp()
    test_seed_frames_without_target_atoms()
    test_seeds_are_not_counted_in_incremental_mode()
    test_restart_does_not_seed_twice()
