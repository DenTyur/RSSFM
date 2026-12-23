"""Independent check for the three Br HDF5 states on their periodic FFT grid.

Usage: python src/python/verify_br_ground.py ORIGINALS out/ground_state
Requires numpy, scipy and h5py. No input files are modified.
"""
import argparse
import csv
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

EV = 27.211385


def potential(role, x, params):
    if role == "external":
        return -params["c1"] * np.exp(-(x / params["c2"]) ** 2)
    core = -1 / np.hypot(x, params["a"])
    if role == "inner":
        return core
    return core[:, None] + core + 1 / np.hypot(x[:, None] - x, params["b"])


def hamiltonian(v, dx):
    k = (2 * np.pi * np.fft.fftfreq(len(v), dx)) ** 2 / 2
    if v.ndim == 2:
        k = k[:, None] + k

    def apply(psi):
        return np.fft.ifftn(k * np.fft.fftn(psi)) + v * psi

    return apply


def ground(v, dx):
    apply = hamiltonian(v, dx)

    def matvec(z):
        return apply(z.reshape(v.shape)).real.ravel()

    op = LinearOperator((v.size, v.size), matvec=matvec, dtype=float)
    values, states = eigsh(op, k=2, which="SA", tol=1e-12,
                           v0=np.random.default_rng(42).standard_normal(v.size))
    ref = states[:, 0].reshape(v.shape) / np.sqrt(dx ** v.ndim)
    err = np.linalg.norm(apply(ref) - values[0] * ref) / np.linalg.norm(ref)
    if err > 1e-10:
        raise RuntimeError(f"unconverged reference, residual = {err}")
    return values, ref


def read(path):
    with h5py.File(path) as f:
        psi = (f["WaveFunction/psi_re"][:].astype(float)
               + 1j * f["WaveFunction/psi_im"][:].astype(float))
        x = f["Xspace/x0"][:].astype(float)
        params = dict(f["AtomicPotential"].attrs)
        if psi.shape != (len(x),) * psi.ndim or not np.isfinite(psi).all():
            raise ValueError(f"{path}: invalid wavefunction")
        if psi.ndim == 2 and not np.array_equal(f["Xspace/x1"][:], x):
            raise ValueError(f"{path}: nonidentical electron grids")
        if "TimeFFT" in f:
            recorded = float(f["TimeFFT/Energy"][()])
            res = float(f["TimeFFT"].attrs["Delta_Energy [eV]"])
        else:
            recorded = float(f["GroundState/energy_ev"][()])
            res = ""
    return psi, x, params, recorded, res


def metrics(role, old, new, refine_grid):
    a, x, params, energy, res = read(old)
    b, y, _, new_energy, _ = read(new)
    dx = x[1] - x[0]
    if not (dx > 0 and np.allclose(np.diff(x), dx) and np.array_equal(x, y)
            and a.shape == b.shape and len(x) % 2 == 0):
        raise ValueError("inconsistent grids")
    dv = dx ** a.ndim
    v = potential(role, x, params)
    apply = hamiltonian(v, dx)
    values, ref = ground(v, dx)
    finer = ""
    if refine_grid:
        xx = x[0] + np.arange(2 * len(x)) * dx / 2
        finer = ground(potential(role, xx, params), dx / 2)[0][0] * EV
    for source, psi, stored, spacing in [("input", a, energy, res),
                                        ("rssfm", b, new_energy, "")]:
        norm_sq = np.vdot(psi, psi).real * dv
        if not norm_sq > 0:
            raise ValueError("zero norm")
        psi = psi / np.sqrt(norm_sq)
        hp = apply(psi)
        e = np.vdot(psi, hp).real * dv
        residual = np.linalg.norm(hp - e * psi) * np.sqrt(dv)
        overlap = np.vdot(psi, ref) * dv
        psi *= np.exp(1j * np.angle(overlap))
        inverse = (-np.arange(len(x))) % len(x)
        parity = psi[np.ix_(*([inverse] * a.ndim))]
        row = dict(state=role, source=source, norm_sq=norm_sq, stored_eV=stored,
                   FFT_bin_eV=spacing, expectation_eV=e * EV, reference_eV=values[0] * EV,
                   first_excited_eV=values[1] * EV, half_dx_eV=finer,
                   residual_Ha=residual, fidelity_reference=min(1., abs(overlap) ** 2),
                   phase_aligned_L2=np.linalg.norm(psi - ref) * np.sqrt(dv),
                   parity_L2=np.linalg.norm(psi - parity) * np.sqrt(dv),
                   exchange_L2=np.linalg.norm(psi.T - psi) * np.sqrt(dv) if a.ndim == 2 else "")
        for radius in (8, 10, 15, 20):
            mask = abs(x) > radius
            if a.ndim == 2:
                mask = mask[:, None] & mask
            row[f"P_{radius}"] = np.sum(abs(psi[mask]) ** 2) * dv
            row[f"P_ref_{radius}"] = np.sum(abs(ref[mask]) ** 2) * dv
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("originals", type=Path)
    parser.add_argument("computed", type=Path)
    parser.add_argument("--half-dx", action="store_true", help="Repeat eigsh with dx/2")
    args = parser.parse_args()
    writer = None
    for role in ("external", "inner", "interact"):
        count = 2 if role == "interact" else 1
        old = args.originals / f"br{count}e1d_N120_dx05_{role}.hdf5"
        new = args.computed / f"br_{role}.hdf5"
        for row in metrics(role, old, new, args.half_dx):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
