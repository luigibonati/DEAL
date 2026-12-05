from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import os
import sys
from pprint import pformat
from copy import deepcopy
import time

from ase import Atoms
from ase.io import read, write
from ase.calculators.singlepoint import SinglePointCalculator

from .config import DataConfig, DEALConfig, SGPConfig
from .model import DealActiveLearningModel
from .restart import restart_filename, truncate_xyz, write_restart

_RUN_THRESHOLD = object()  # write_full_trajectory default: the run threshold
from .runtime import format_runtime_info


class DEAL:
    """
    Minimal DEAL-style selector:

    - iterate over a trajectory (ASE files)
    - for each frame:
        * read energy/forces/stress from the file
        * evaluate SGP and its uncertainties
        * if uncertainty is above threshold -> "select" frame and update SGP

    Outputs:
        <output_prefix>_selected.xyz
        <output_prefix>_sgp.json
    """

    def __init__(
        self, data_cfg: DataConfig, deal_cfg: DEALConfig, sgp_cfg: SGPConfig
    ):

        # Configure using provided config objects
        self.configure_run(data_cfg, deal_cfg, sgp_cfg)

        if self.deal_cfg.verbose:
            print(format_runtime_info())
            if self._use_local_uncertainty_fast_path():
                print(
                    "[INFO] Optimization: local uncertainty fast path enabled "
                    "(training labels, Kuf, posterior mean, and QR are skipped)."
                )
            print("[INFO] Configurations:")
            print("-", pformat(self.data_cfg))
            print("-", pformat(self.deal_cfg))
            print("-", pformat(self.sgp_cfg),"\n")

        # Timing accumulation
        self.timers = {
            "start": time.perf_counter(),
            "total": 0.0,
            "extract_dft": 0.0,
            "predict": 0.0,
            "update": 0.0,
            "io_write": 0.0,
            "other": 0.0,
            "frames": 0,
        }
        # wall_time is measured from here; the CLI moves it to its own start
        self.wall_start = self.timers["start"]
        # extra state (configuration, incremental iteration) stored in the
        # restart file; filled by the CLI
        self.restart_context = {}
        self._max_step_time = 0.0
        self._checkpoint_time = 0.0

    def configure_run(
        self,
        data_cfg: Optional[DataConfig] = None,
        deal_cfg: Optional[DEALConfig] = None,
        sgp_cfg: Optional[SGPConfig] = None,
    ) -> None:
        """
        Setup configuration objects when provided.
        SGP is rebuilt only when sgp_cfg is provided.
        """
        data_changed = data_cfg is not None
        deal_changed = deal_cfg is not None
        sgp_changed = sgp_cfg is not None

        if data_changed:
            if not isinstance(data_cfg, DataConfig):
                raise TypeError(
                    f"Expected DataConfig for data_cfg, got {type(data_cfg)}."
                )
            self.data_cfg = data_cfg
            self.rng = np.random.default_rng(self.data_cfg.seed)

        if deal_changed:
            if not isinstance(deal_cfg, DEALConfig):
                raise TypeError(
                    f"Expected DEALConfig for deal_cfg, got {type(deal_cfg)}."
                )
            self.deal_cfg = deal_cfg

        if sgp_changed:
            if not isinstance(sgp_cfg, SGPConfig):
                raise TypeError(
                    f"Expected SGPConfig for sgp_cfg, got {type(sgp_cfg)}."
                )
            self.sgp_cfg = sgp_cfg

        if data_changed and not sgp_changed and self.sgp_cfg.species is not None:
            missing = set(self._get_species()) - set(self.sgp_cfg.species)
            if missing:
                raise ValueError(
                    f"Input contains species {sorted(missing)} not covered by the SGP model "
                    f"(species={sorted(self.sgp_cfg.species)}). "
                    "Pass sgp_cfg to configure_run to rebuild SGP."
                )

        if sgp_changed:
            if self.sgp_cfg.species is None:
                self.sgp_cfg.species = self._get_species()
            self.model = DealActiveLearningModel(self.sgp_cfg)
            self.sgp_calc = self.model.calculator
            self.kernels = self.model.kernels
            self.gp = self.model.gp
            self.selected_frames = []
            self.dft_count = 0
            self.seed_count = 0
            self._seeded = False
            self.full_trajectory_count = 0

        self.last_dft_step = -(10**9)

    # ------------------------------------------------------------------
    # basic helpers
    # ------------------------------------------------------------------

    def _use_local_uncertainty_fast_path(self) -> bool:
        # The saved GP (save_gp/restart) is then uncertainty-only, also on
        # labeled data: DEAL never uses its energy/force predictions.
        return self.sgp_cfg.variance_type == "local" and not self.deal_cfg.train_hyps

    @staticmethod
    def _copy_atoms_with_results(atoms: Atoms) -> Atoms:
        copied = atoms.copy()
        if atoms.calc is not None:
            copied.calc = SinglePointCalculator(copied)
            copied.calc.results = deepcopy(getattr(atoms.calc, "results", {}) or {})
        return copied

    def _frames(self):
        """Generator over frames prepared in DataConfig."""
        for atoms in self.data_cfg.images or []:
            yield self._copy_atoms_with_results(atoms)

    def _get_species(self):
        """
        Detect species automatically using the DataConfig instance.
        Scans all frames, since frames may have different compositions.
        """
        images = self.data_cfg.images or []
        if not images:
            raise ValueError("Could not detect species: no input frames available.")
        species = set()
        for atoms in list(images) + self._read_seed_frames():
            species.update(np.unique(atoms.numbers).tolist())
        return sorted(species)

    # ------------------------------------------------------------------
    # seed frames
    # ------------------------------------------------------------------
    def _read_seed_frames(self) -> List[Atoms]:
        """Read the frames listed in deal_cfg.seed_frames (cached per file list)."""
        files = getattr(self.deal_cfg, "seed_frames", None) or []
        cache = getattr(self, "_seed_cache", None)
        if cache is None or cache[0] != files:
            frames = []
            for filename in files:
                frames += read(filename, index=":", format="extxyz")
            self._seed_cache = (list(files), frames)
        return self._seed_cache[1]

    @staticmethod
    def _seed_target_atoms(frame: Atoms, label: str) -> List[int]:
        """Return the validated info["target_atoms"] of a seed frame."""
        if "target_atoms" not in frame.info:
            raise ValueError(f"Seed frame {label} has no info['target_atoms'].")
        # atleast_1d: extxyz reads a single index back as a scalar
        target_atoms = np.atleast_1d(np.asarray(frame.info["target_atoms"]))
        if target_atoms.ndim != 1 or not np.issubdtype(target_atoms.dtype, np.integer):
            raise ValueError(
                f"Seed frame {label}: 'target_atoms' must be a list of atom indices."
            )
        target_atoms = [int(index) for index in target_atoms]
        if not target_atoms:
            raise ValueError(f"Seed frame {label}: 'target_atoms' is empty.")
        if len(set(target_atoms)) != len(target_atoms):
            raise ValueError(f"Seed frame {label}: 'target_atoms' has duplicates.")
        if any(index < 0 or index >= len(frame) for index in target_atoms):
            raise ValueError(
                f"Seed frame {label}: 'target_atoms' has an index outside "
                f"0..{len(frame) - 1}."
            )
        return target_atoms

    def _seed_gp(self) -> None:
        """
        Build the GP in one shot from the target_atoms of the seed frames.

        All environments are added first and the GP is factorized once (and
        its hyperparameters trained once, with train_hyps). The seed frames
        are written first to <prefix>_selected.xyz (marked with
        info["deal_seed"] = True) with the atoms actually added, so that file
        always lists every environment of the GP and can seed a later run.
        """
        self._seeded = True
        frames = [self._copy_atoms_with_results(f) for f in self._read_seed_frames()]
        if not frames:
            return
        files = ", ".join(self.deal_cfg.seed_frames)
        missing = [f for f in frames if "target_atoms" not in f.info]
        n_missing = len(missing)
        if n_missing and not self.deal_cfg.seed_without_target_atoms:
            raise ValueError(
                f"{n_missing} of the {len(frames)} seed frames in {files} have no "
                "info['target_atoms']. To add all the atomic environments of "
                f"those frames to the GP ({sum(map(len, missing))} environments), "
                "rerun with seed_without_target_atoms: true "
                "(--seed-without-target-atoms)."
            )
        # validate everything before touching the GP
        targets = [
            self._seed_target_atoms(frame, str(i + 1))
            if "target_atoms" in frame.info
            else list(range(len(frame)))
            for i, frame in enumerate(frames)
        ]

        local_only = self._use_local_uncertainty_fast_path()
        t0 = time.perf_counter()
        for frame, target_atoms in zip(frames, targets):
            dft_forces, dft_energy, dft_stress = self._extract_dft(frame)
            self.model.update(
                atoms=self.model.to_model_atoms(frame),
                train_atoms=target_atoms,
                dft_forces=dft_forces,
                dft_energy=dft_energy,
                dft_stress=dft_stress,
                force_only=self.deal_cfg.force_only,
                local_uncertainty_only=local_only,
                update_matrices=False,
            )
        self.model.update_matrices(
            local_uncertainty_only=local_only,
            train_hyperparameters=self.deal_cfg.train_hyps,
        )
        self.timers["update"] += time.perf_counter() - t0
        for frame, target_atoms in zip(frames, targets):
            self._store_selected_frame(None, frame, target_atoms, seed=True)
        n_all = f" ({n_missing} with all their atoms)" if n_missing else ""
        print(
            f"[DEAL] Seeded the GP with {sum(map(len, targets))} environments from "
            f"{len(frames)} frames{n_all} of {files} "
            f"in {time.perf_counter() - t0:.2f} s."
        )

    def _extract_dft(self, ase_atoms):
        """
        Extract any DFT forces / energy / stress available on a frame.

        Labels are optional: DEAL can select configurations from geometry and
        local uncertainty alone.  ASE only attaches a calculator to extxyz
        frames that contain calculator results, so an absent calculator is a
        valid representation of an unlabeled trajectory.
        """
        res = getattr(ase_atoms.calc, "results", {}) or {}
        forces = np.asarray(res["forces"]) if "forces" in res else None
        energy = (
            float(res["energy"])
            if "energy" in res
            else (
                float(ase_atoms.info["energy"])
                if "energy" in ase_atoms.info
                else None
            )
        )
        stress = res.get("stress", None)

        return forces, energy, stress

    def _print_progress(self, step: int, elapsed: float, step_time: float):
        msg = f"[DEAL] Examined: {step+1:>5} | Selected: {self.dft_count - self.seed_count:>5} | Speed: {step_time:6.2f} s/step | Elapsed: {elapsed:8.2f} s"
        sys.stdout.write("\r" + msg)
        sys.stdout.flush()

    @staticmethod
    def _format_atom_indices(atom_indices: Sequence[int], limit: int = 20) -> str:
        """Format atom indices without letting debug lines grow without bound."""
        indices = [int(index) for index in atom_indices]
        shown = ",".join(str(index) for index in indices[:limit])
        if len(indices) > limit:
            shown += f",...(+{len(indices) - limit})"
        return f"[{shown}]"

    def _debug(self, step: int, **fields) -> None:
        """Write a labelled, grep-friendly debug record for one frame event."""
        if not self.deal_cfg.debug:
            return
        details = " | ".join(f"{key}={value}" for key, value in fields.items())
        sys.stdout.write(f"\r[DEBUG] step={step + 1} | {details}\n")

    def _get_candidate_mask(self, ase_frame) -> Optional[np.ndarray]:
        """Return a boolean candidate mask from the configured frame array."""
        if self.deal_cfg.mask is None or self.deal_cfg.mask is False:
            return None

        key = "deal_mask" if self.deal_cfg.mask is True else self.deal_cfg.mask
        if key not in ase_frame.arrays:
            raise RuntimeError(
                f"Frame is missing per-atom mask array '{key}'. "
                "Set 'mask: false' to use all atoms or prepare/provide the mask array."
            )

        values = np.asarray(ase_frame.arrays[key])
        n_atoms = len(ase_frame)
        if values.shape[0] != n_atoms:
            raise RuntimeError(
                f"Per-atom mask array '{key}' has incompatible shape "
                f"{values.shape}; expected first dimension {n_atoms}."
            )
        if values.ndim > 1:
            values = np.nanmax(values.reshape(n_atoms, -1).astype(float), axis=1)

        return values.astype(bool)

    def _apply_candidate_mask(
        self, atomic_uncertainty: np.ndarray, mask: Optional[np.ndarray]
    ) -> np.ndarray:
        """Mark atoms excluded by a candidate mask as ineligible."""
        if mask is None:
            return atomic_uncertainty
        filtered = atomic_uncertainty.copy()
        filtered[~mask] = -1.0
        return filtered

    @staticmethod
    def _filter_atoms_by_mask(
        atom_indices: Sequence[int], mask: Optional[np.ndarray]
    ) -> List[int]:
        if mask is None:
            return list(atom_indices)
        return [idx for idx in atom_indices if 0 <= idx < len(mask) and mask[idx]]

    def _select_masked_target_atoms(self, atoms, mask: np.ndarray):
        """Select target atoms using only atoms that pass the candidate mask."""
        threshold = self.deal_cfg.threshold
        update_threshold = self.deal_cfg.update_threshold
        candidate_atoms = np.flatnonzero(mask)
        if len(candidate_atoms) == 0:
            return True, []

        max_stds = {}
        for atom_index in candidate_atoms:
            max_stds[int(atom_index)] = float(np.max(atoms.stds[atom_index]))

        sorted_atoms = sorted(candidate_atoms.tolist(), key=lambda idx: max_stds[idx])
        target_atoms = [
            atom_index
            for atom_index in sorted_atoms
            if max_stds[atom_index] > update_threshold
        ]
        std_in_bound = max_stds[sorted_atoms[-1]] <= threshold
        if std_in_bound:
            target_atoms = []
        return std_in_bound, target_atoms

    def _store_full_trajectory_frame(
        self, step: int, ase_frame
    ) -> None:
        """
        Store one evaluated frame with its on-the-fly atomic uncertainty.

        Frames are appended across incremental iterations, so a frame can
        appear once per iteration that evaluated it (see info["threshold"]).
        """
        if self.deal_cfg.save_full_trajectory is not True:
            return
        frame = ase_frame.copy()
        frame.info["step"] = step
        frame.info["threshold"] = self.deal_cfg.threshold
        write(
            f"{self.deal_cfg.output_prefix}_trajectory_uncertainty.xyz",
            frame,
            append=(self.full_trajectory_count != 0),
        )
        self.full_trajectory_count += 1

    def write_full_trajectory(
        self,
        images: Optional[Sequence[Atoms]] = None,
        filename: Optional[str] = None,
        threshold=_RUN_THRESHOLD,
        description: Optional[str] = None,
    ) -> None:
        """
        Write all frames with atomic uncertainties predicted by the current GP.

        Called once the selection is finished, so every frame is scored by
        the same (final) model; deal-evaluate uses it with a loaded model.
        threshold (default: the run threshold; None to skip) is only used
        for the printed summary.
        """
        images = list(self.data_cfg.images if images is None else images or [])
        if filename is None:
            filename = f"{self.deal_cfg.output_prefix}_trajectory_uncertainty.xyz"
        if threshold is _RUN_THRESHOLD:
            threshold = self.deal_cfg.threshold
        if description is None:
            description = f"the final GP ({self.dft_count - self.seed_count} selected frames)"
        print(f"\n[DEAL] Re-evaluating {len(images)} frames with {description}.")
        t_start = time.perf_counter()
        max_uncertainties = []
        for step, atoms in enumerate(images):
            frame = self._copy_atoms_with_results(atoms)
            candidate_mask = self._get_candidate_mask(frame)
            if candidate_mask is not None and not np.any(candidate_mask):
                atomic_uncertainty = np.full(len(frame), -1.0, dtype=float)
            else:
                candidate_atoms = (
                    np.flatnonzero(candidate_mask).astype(int).tolist()
                    if candidate_mask is not None
                    else None
                )
                atomic_uncertainty = self.model.predict_uncertainty(
                    self.model.to_model_atoms(frame), candidate_atoms=candidate_atoms
                )
                atomic_uncertainty = self._apply_candidate_mask(
                    atomic_uncertainty, candidate_mask
                )
            frame.arrays["atomic_uncertainty"] = atomic_uncertainty
            frame.info["max_atomic_uncertainty"] = (
                float(np.nanmax(atomic_uncertainty))
                if np.any(np.isfinite(atomic_uncertainty))
                else float("nan")
            )
            frame.info["step"] = step
            max_uncertainties.append(frame.info["max_atomic_uncertainty"])
            write(filename, frame, append=(step != 0))
            sys.stdout.write(
                f"\r[DEAL] Evaluated: {step + 1:>5}/{len(images)} | "
                f"Elapsed: {time.perf_counter() - t_start:8.2f} s"
            )
            sys.stdout.flush()
        print("")

        max_uncertainties = np.asarray(max_uncertainties, dtype=float)
        valid = max_uncertainties[np.isfinite(max_uncertainties) & (max_uncertainties >= 0)]
        print(f"[OUTPUT] Saved full trajectory with atomic uncertainty to: {filename}")
        if len(valid):
            print(
                f"         max_atomic_uncertainty per frame: min {valid.min():.4g} | "
                f"mean {valid.mean():.4g} | max {valid.max():.4g}"
            )
            if threshold is not None:
                n_above = int(np.count_nonzero(valid > threshold))
                print(
                    f"         frames above threshold ({threshold:.4g}): "
                    f"{n_above}/{len(valid)}"
                )

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    def run(self, start_step: int = 0) -> bool:
        """
        Process the frames from start_step on.

        Returns False if the run stopped because wall_time was reached (a
        restart checkpoint is then written), True when all frames were done.
        """
        if self.deal_cfg.seed_frames and not self._seeded:
            self._seed_gp()
        previous_start = None
        for step, ase_frame in enumerate(self._frames()):
            if step < start_step:  # already processed before the restart
                continue
            now = time.perf_counter()
            if previous_start is not None:
                self._max_step_time = max(self._max_step_time, now - previous_start)
            previous_start = now
            if self._wall_time_reached(now):
                print(
                    f"\n[DEAL] Wall time ({self.deal_cfg.wall_time:.0f} s) almost reached: "
                    f"stopping before frame {step + 1}/{len(self.data_cfg.images)}."
                )
                self.write_checkpoint(next_step=step)
                return False
            self.timers["frames"] += 1
            step_start = time.perf_counter()
            init_frame = False
            # 1) DFT labels from original ASE frame
            t0 = time.perf_counter()
            dft_forces, dft_energy, dft_stress = self._extract_dft(ase_frame)
            dt = time.perf_counter() - t0
            self.timers["extract_dft"] += dt

            candidate_mask = self._get_candidate_mask(ase_frame)
            if (
                candidate_mask is not None
                and not np.any(candidate_mask)
            ):
                ase_frame.arrays["atomic_uncertainty"] = np.full(
                    len(ase_frame),
                    -1.0,
                    dtype=float,
                )
                ase_frame.info["max_atomic_uncertainty"] = -1.0
                if self.deal_cfg.save_full_trajectory is True:
                    t_io0 = time.perf_counter()
                    self._store_full_trajectory_frame(step, ase_frame)
                    self.timers["io_write"] += time.perf_counter() - t_io0
                self._debug(
                    step,
                    decision="skip",
                    reason="empty_candidate_mask",
                    candidates=f"0/{len(ase_frame)}",
                )
                elapsed = time.perf_counter() - self.timers["start"]
                step_time = time.perf_counter() - step_start
                self._print_progress(step, elapsed, step_time)
                continue

            # 2) Convert to SGP atoms for calculations & uncertainties
            atoms = self.model.to_model_atoms(ase_frame)

            # 2a) INITIALIZATION: if GP has no training data, use first frame
            #     to bootstrap the model (no uncertainty check).
            if self.model.training_size == 0:
                t_up0 = time.perf_counter()
                init_frame = True
                init_candidate_mask = candidate_mask
                if isinstance(self.deal_cfg.initial_atoms, list):
                    init_atoms = self._filter_atoms_by_mask(
                        self.deal_cfg.initial_atoms, init_candidate_mask
                    )
                else:
                    unique_species = sorted(set(atoms.get_atomic_numbers().tolist()))
                    idx_species = {sp: [] for sp in unique_species}
                    for sp in unique_species:
                        idx_species[sp] = [
                            i for i, at in enumerate(atoms) if at.number == sp
                        ]
                        idx_species[sp] = self._filter_atoms_by_mask(
                            idx_species[sp], init_candidate_mask
                        )
                        self.rng.shuffle(
                            idx_species[sp]
                        )  # indices of this species randomly shuffle
                    unique_species = [
                        sp for sp in unique_species if len(idx_species[sp]) > 0
                    ]

                    if self.deal_cfg.initial_atoms is None:  # use 1 atom per species
                        init_atoms = [idx_species[sp][0] for sp in unique_species]
                    else:  # use fraction of atoms per species
                        init_atoms = []
                        for sp in unique_species:
                            init_atoms += idx_species[sp][
                                : int(
                                    np.ceil(
                                        self.deal_cfg.initial_atoms
                                        * len(idx_species[sp])
                                    )
                                )
                            ]
                if init_candidate_mask is not None and len(init_atoms) == 0:
                    ase_frame.arrays["atomic_uncertainty"] = np.full(
                        len(ase_frame),
                        -1.0,
                        dtype=float,
                    )
                    ase_frame.info["max_atomic_uncertainty"] = -1.0
                    if self.deal_cfg.save_full_trajectory is True:
                        t_io0 = time.perf_counter()
                        self._store_full_trajectory_frame(step, ase_frame)
                        self.timers["io_write"] += time.perf_counter() - t_io0
                    self._debug(
                        step,
                        decision="skip",
                        reason="no_bootstrap_atoms_after_mask",
                        candidates=f"{int(np.count_nonzero(init_candidate_mask))}/{len(atoms)}",
                    )
                    elapsed = time.perf_counter() - self.timers["start"]
                    step_time = time.perf_counter() - step_start
                    self._print_progress(step, elapsed, step_time)
                    continue
                self.model.update(
                    atoms=atoms,
                    train_atoms=init_atoms,
                    dft_forces=dft_forces,
                    dft_energy=dft_energy,
                    dft_stress=dft_stress,
                    force_only=self.deal_cfg.force_only,
                    train_hyperparameters=self.deal_cfg.train_hyps,
                    local_uncertainty_only=self._use_local_uncertainty_fast_path(),
                )
                bootstrap_time = time.perf_counter() - t_up0
                self.timers["update"] += bootstrap_time
                self._debug(
                    step,
                    event="bootstrap",
                    candidates=(
                        f"{int(np.count_nonzero(init_candidate_mask))}/{len(atoms)}"
                        if init_candidate_mask is not None
                        else f"{len(atoms)}/{len(atoms)}"
                    ),
                    train_atoms=len(init_atoms),
                    train_indices=self._format_atom_indices(init_atoms),
                    update_s=f"{bootstrap_time:.3f}",
                )

            # 3) Predict with SGP and compute uncertainties
            t_pred0 = time.perf_counter()
            candidate_atoms = (
                np.flatnonzero(candidate_mask).astype(int).tolist()
                if candidate_mask is not None
                else None
            )
            atomic_uncertainty = self.model.predict_uncertainty(
                atoms, candidate_atoms=candidate_atoms
            )
            atomic_uncertainty = self._apply_candidate_mask(
                atomic_uncertainty, candidate_mask
            )
            ase_frame.arrays["atomic_uncertainty"] = atomic_uncertainty
            ase_frame.info["max_atomic_uncertainty"] = (
                float(np.nanmax(atomic_uncertainty))
                if np.any(np.isfinite(atomic_uncertainty))
                else float("nan")
            )

            if self.deal_cfg.save_full_trajectory is True:
                t_io0 = time.perf_counter()
                self._store_full_trajectory_frame(step, ase_frame)
                self.timers["io_write"] += time.perf_counter() - t_io0

            max_atom_added = (
                self.deal_cfg.max_atoms_added
                if isinstance(self.deal_cfg.max_atoms_added, int)
                else int(np.ceil(self.deal_cfg.max_atoms_added * len(atoms)))
            )
            if candidate_mask is None:
                std_in_bound, target_atoms = self.model.select_atoms_by_uncertainty(
                    atoms,
                    threshold=self.deal_cfg.threshold,
                    update_threshold=self.deal_cfg.update_threshold,
                )
            else:
                std_in_bound, target_atoms = self.model.select_atoms_by_uncertainty(
                    atoms,
                    threshold=self.deal_cfg.threshold,
                    update_threshold=self.deal_cfg.update_threshold,
                    candidate_mask=candidate_mask,
                )
            if (
                0 < max_atom_added < len(target_atoms)
            ):  # only keep up to max_atoms_added atoms
                target_atoms = target_atoms[-max_atom_added:]
            predict_time = time.perf_counter() - t_pred0
            self.timers["predict"] += predict_time

            steps_since_last = step - self.last_dft_step
            update_time = 0.0

            if (not std_in_bound) and (
                steps_since_last >= self.deal_cfg.min_steps_with_model
            ):
                # Select this frame & update GP
                t_up0 = time.perf_counter()
                self.last_dft_step = step
                self._store_selected_frame(
                    step,
                    ase_frame,
                    target_atoms + init_atoms if init_frame else target_atoms,
                )
                self.model.update(
                    atoms=atoms,
                    train_atoms=list(target_atoms),
                    dft_forces=dft_forces,
                    dft_energy=dft_energy,
                    dft_stress=dft_stress,
                    force_only=self.deal_cfg.force_only,
                    train_hyperparameters=self.deal_cfg.train_hyps,
                    local_uncertainty_only=self._use_local_uncertainty_fast_path(),
                )
                update_time = time.perf_counter() - t_up0
                self.timers["update"] += update_time
                decision = "select"
                reason = "uncertainty_above_threshold"
            elif (
                std_in_bound and init_frame
            ):  # In initial frame case, store selected frame even if stds are okay
                self.last_dft_step = step
                self._store_selected_frame(step, ase_frame, target_atoms=init_atoms)
                decision = "select"
                reason = "bootstrap_frame"
            elif not std_in_bound:
                decision = "defer"
                reason = "min_steps_with_model"
            else:
                decision = "skip"
                reason = "uncertainty_within_threshold"

            if self.deal_cfg.debug:
                candidate_indices = (
                    np.flatnonzero(candidate_mask)
                    if candidate_mask is not None
                    else np.arange(len(atoms))
                )
                # Selection uses the largest component of atoms.stds, whereas
                # exported atomic_uncertainty may be a vector norm. Report the
                # same quantity that actually drives the threshold decision.
                selection_stds = np.asarray(
                    [
                        float(np.max(atoms.stds[index]))
                        for index in candidate_indices
                    ]
                )
                finite_selection_stds = selection_stds[
                    np.isfinite(selection_stds)
                ]
                max_selection_std = (
                    float(np.max(finite_selection_stds))
                    if len(finite_selection_stds)
                    else float("nan")
                )
                atoms_above_update = int(
                    np.count_nonzero(
                        finite_selection_stds > self.deal_cfg.update_threshold
                    )
                )
                selected_atoms = (
                    target_atoms + init_atoms if init_frame else target_atoms
                )
                self._debug(
                    step,
                    decision=decision,
                    reason=reason,
                    max_selection_std=f"{max_selection_std:.6g}",
                    threshold=f"{self.deal_cfg.threshold:.6g}",
                    update_threshold=f"{self.deal_cfg.update_threshold:.6g}",
                    candidates=f"{len(candidate_indices)}/{len(atoms)}",
                    above_update=atoms_above_update,
                    target_cap=max_atom_added,
                    selected_atoms=(
                        len(selected_atoms) if decision == "select" else 0
                    ),
                    train_atoms=len(target_atoms) if decision == "select" else 0,
                    selected_indices=self._format_atom_indices(
                        selected_atoms if decision == "select" else []
                    ),
                    steps_since_update=(
                        "bootstrap" if init_frame else steps_since_last
                    ),
                    min_steps=self.deal_cfg.min_steps_with_model,
                    predict_s=f"{predict_time:.3f}",
                    update_s=f"{update_time:.3f}",
                )
            # ========== print progress ==========
            elapsed = time.perf_counter() - self.timers["start"]
            step_time = time.perf_counter() - step_start
            self._print_progress(step, elapsed, step_time)

        # newline so terminal prompt doesn't collide with progress line
        print("")

        # ------------------------------------------------------------------
        # outputs
        # ------------------------------------------------------------------
        if self.selected_frames and self.deal_cfg.verbose:
            print(f"[OUTPUT] Saved selected frames to: {self.deal_cfg.output_prefix}_selected.xyz")

        if self.selected_frames and self.deal_cfg.save_gp:
            # Save final SGP model
            t_io0 = time.perf_counter()
            self.model.write(f"{self.deal_cfg.output_prefix}_sgp.json")
            self.timers["io_write"] += time.perf_counter() - t_io0
            if self.deal_cfg.verbose:
                print(
                    f"[OUTPUT] Saved GP model to {self.deal_cfg.output_prefix}_sgp.json"
                )

        if self.deal_cfg.save_full_trajectory is True and self.deal_cfg.verbose:
            print(
                f"[OUTPUT] Saved on-the-fly atomic uncertainty of every evaluated frame "
                f"({self.full_trajectory_count} so far) to: "
                f"{self.deal_cfg.output_prefix}_trajectory_uncertainty.xyz"
            )

        # final total time

        self.timers["total"] = time.perf_counter() 

        if self.deal_cfg.verbose:
            total = self.timers["total"] - self.timers["start"]
            extract = self.timers["extract_dft"]
            pred = self.timers["predict"]
            upd = self.timers["update"]
            iow = self.timers["io_write"]
            oth = max(0.0, total - (extract + pred + upd + iow))
            self.timers["other"] = oth
            frames = self.timers["frames"]
            seconds_per_frame = total / frames if frames else 0.0
            frames_per_second = frames / total if total > 0 else 0.0
            percent_scale = 100.0 / total if total > 0 else 0.0

            print("\n[TIMING] Overall performance:")
            print(f"  frames examined : {frames:8d}")
            print(f"  frames selected : {self.dft_count - self.seed_count:8d}")
            if self.seed_count:
                print(f"  seed frames     : {self.seed_count:8d}")
            print(f"  total           : {total:8.2f}")
            print(f"  time per frame  : {seconds_per_frame:8.3f} s")
            print(f"  throughput      : {frames_per_second:8.3f} frames/s")
            print("  breakdown (s):")
            print(f"    extract_dft   : {extract:8.2f} ({extract * percent_scale:4.1f}%)")
            print(f"    predict       : {pred:8.2f} ({pred * percent_scale:4.1f}%)")
            print(f"    update        : {upd:8.2f} ({upd * percent_scale:4.1f}%)")
            print(f"    io_write      : {iow:8.2f} ({iow * percent_scale:4.1f}%)")
            print(f"    other         : {oth:8.2f} ({oth * percent_scale:4.1f}%)")

        if self.deal_cfg.save_full_trajectory == "final":
            self.write_full_trajectory()
        return True

    # ------------------------------------------------------------------
    # restart
    # ------------------------------------------------------------------
    def _wall_time_reached(self, now: float) -> bool:
        """True if one more frame plus a checkpoint might not fit in wall_time."""
        if self.deal_cfg.wall_time is None:
            return False
        margin = 2.0 * self._max_step_time + 2.0 * self._checkpoint_time + 5.0
        return now - self.wall_start + margin >= self.deal_cfg.wall_time

    def _output_files(self) -> dict:
        prefix = self.deal_cfg.output_prefix
        return {
            "sgp_file": os.path.abspath(f"{prefix}_sgp.json"),
            "selected_file": os.path.abspath(f"{prefix}_selected.xyz"),
            "trajectory_file": os.path.abspath(f"{prefix}_trajectory_uncertainty.xyz"),
        }

    def write_checkpoint(
        self, next_step: int, completed: bool = False, finished: bool = False
    ) -> str:
        """
        Write <prefix>_sgp.json and <prefix>.restart.

        next_step is the first frame of the current run not yet processed;
        completed marks a run (iteration) whose frames were all processed;
        finished marks the whole selection as done.
        """
        t0 = time.perf_counter()
        files = self._output_files()
        self.model.write(files["sgp_file"])
        filename = restart_filename(self.deal_cfg.output_prefix)
        write_restart(
            filename,
            {
                **self.restart_context,
                "finished": finished,
                "run": {
                    "step": next_step,
                    "completed": completed,
                    "frame_order": [
                        int(atoms.info["original_frame"])
                        for atoms in self.data_cfg.images
                    ],
                    "threshold": self.deal_cfg.threshold,
                    "dft_count": self.dft_count,
                    "full_trajectory_count": self.full_trajectory_count,
                    "last_dft_step": self.last_dft_step,
                    **files,
                },
            },
        )
        self._checkpoint_time = time.perf_counter() - t0
        print(f"[OUTPUT] Saved restart checkpoint to: {filename}")
        return filename

    def load_model(self, filename: str) -> None:
        """Replace the GP with one saved by save_gp/restart (<prefix>_sgp.json)."""
        model = DealActiveLearningModel.from_file(filename)
        missing = set(self._get_species()) - set(model.gp.species_map)
        if missing:
            raise ValueError(
                f"Input contains species {sorted(missing)} not covered by the "
                f"GP in {filename} (species={sorted(model.gp.species_map)})."
            )
        self.model = model
        self.sgp_calc = self.model.calculator
        self.kernels = self.model.kernels
        self.gp = self.model.gp

    def restore(self, state: dict) -> None:
        """Load the GP and counters of a restart file and trim the outputs to it."""
        run = state["run"]
        self.load_model(run["sgp_file"])
        self.dft_count = run["dft_count"]
        self.full_trajectory_count = run["full_trajectory_count"]
        self.selected_frames = truncate_xyz(run["selected_file"], self.dft_count)
        # the seed frames are in the saved GP and selected file already
        self.seed_count = sum(bool(f.info.get("deal_seed")) for f in self.selected_frames)
        self._seeded = True
        if self.deal_cfg.save_full_trajectory is True:
            truncate_xyz(run["trajectory_file"], self.full_trajectory_count)
        if not run["completed"]:
            self.last_dft_step = run["last_dft_step"]
        print(
            f"[DEAL] Restarted from {run['sgp_file']} "
            f"({self.dft_count - self.seed_count} selected frames so far)."
        )

    def _store_selected_frame(
        self, step: Optional[int], ase_frame, target_atoms: Sequence[int], seed: bool = False
    ):
        """Keep a copy of the selected ASE frame for writing to XYZ.

        A seed frame keeps the step, original_frame and threshold of the run
        that selected it, and is marked with info["deal_seed"] = True.

        ``Atoms.copy()`` deliberately omits the attached calculator.  For
        extxyz input, however, ASE keeps the reference energy and forces in
        that calculator's results rather than in ``Atoms.info``/``arrays``.
        Use the result-preserving copy helper so the selected trajectory
        remains suitable as labelled training data.
        """
        sel = self._copy_atoms_with_results(ase_frame)
        if seed:
            sel.info["deal_seed"] = True
        else:
            sel.info.pop("deal_seed", None)
            sel.info["step"] = step
            if "original_frame" not in sel.info:
                sel.info["original_frame"] = step
            sel.info["threshold"] = self.deal_cfg.threshold
        sel.info["target_atoms"] = np.array(target_atoms, dtype=int)
        t_io0 = time.perf_counter()
        write(f"{self.deal_cfg.output_prefix}_selected.xyz", sel, append=(self.dft_count != 0))
        self.timers["io_write"] += time.perf_counter() - t_io0
        self.selected_frames.append(sel)
        self.dft_count += 1
        if seed:
            self.seed_count += 1
