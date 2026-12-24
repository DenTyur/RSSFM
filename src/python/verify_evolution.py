"""Integration checks for run1d..run4d. Build release binaries before running."""
from pathlib import Path
import os
import subprocess
import tempfile

import h5py
import numpy as np
from numpy.testing import assert_allclose

ROOT = Path(__file__).resolve().parents[2]


def launch(root, dims, raw, name, expect_error=False):
    d = sum(dims)
    path = root / (name + ".toml")
    path.write_text(raw, encoding="utf-8")
    cmd = [ROOT / f"target/release/run{d}d", "--config", path, "--output", name]
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True,
                          env={**os.environ, "RAYON_NUM_THREADS": "2"})
    if expect_error:
        assert proc.returncode and "panicked" not in proc.stderr and not (root / name).exists(), proc
    elif proc.returncode:
        raise RuntimeError(proc.stderr)
    return root / name


def wave(path, rep):
    with h5py.File(path) as f:
        group = f["WaveFunction"]
        assert group.attrs["representation"] == rep
        z = group["psi_re"][:].astype(float) + 1j * group["psi_im"][:].astype(float)
        for i, size in enumerate(z.shape):
            assert f[f"Xspace/x{i}"].size == f[f"Pspace/p{i}"].size == size
        return z


def check(root, dims):
    d = sum(dims)
    name = "dims_" + "_".join(map(str, dims))
    n = [12, 10, 8, 6][:d]
    dx = [0.5, 0.625, 0.75, 1.0][:d]
    x0 = [-m * h / 2 for m, h in zip(n, dx)]
    masses = [1.0, 2.5][:len(dims)]
    charges = [-1.0, 0.75][:len(dims)]
    expr = "+".join(f"x{i}^2" for i in range(d))
    raw = f"""
[grid]
x0 = {x0}
dx = {dx}
n = {n}
[time]
t0 = 0.25
dt = 0.02
n_steps = 3
nt = 5
["initial state"]
gaussian_width = 1.0
["atomic potential"]
expression = "k*({expr})"
parameters = {{ k = 0.25 }}
[output]
directory = "unused"
"""
    for dim, m, q in zip(dims, masses, charges):
        raw += f"""
[[particles]]
dim = {dim}
mass = {m}
charge = {q}
"""
    if dims == [1, 1]:
        raw += """
["external field"]
pulse_shape = "ConstantField1D"
amplitude = 0.15
"""
    # Omitting all optional sections must leave no diagnostics or snapshots.
    bare = launch(root, dims, raw, name + "_bare")
    assert {p.name for p in bare.iterdir()} == {"output.log", "manifest.txt"}
    launch(root, dims, raw.replace("dim = ", "dim = 9 # ", 1), name + "_bad", True)
    launch(root, dims, raw.replace("k*(", "unknown*("), name + "_badexpr", True)

    surf = "x" if d == 1 else "r"
    full = raw.replace("[output]", """[output]
save_final_hdf5 = true
save_wavefunctions_hdf5 = true
save_time_series_grid = true
save_plots_png = true
stride = 4""") + f"""
["time fft"]
point = {[0.0] * d}
save_plot = false
["survival probability"]
save_plot = true
["ionization probabilities {surf}_surfaces"]
{surf}_surf = [1.0]
save_plot = true
"""
    out = launch(root, dims, full, name)
    assert not (out / "time_fft.png").exists()
    assert len(list(out.rglob("*.png"))) == 6
    assert len(list(out.glob("time_evol/*/*.hdf5"))) == 4
    times = 0.25 + 0.06 * np.arange(1, 6)
    assert_allclose(np.load(out / "time_evol/t.npy"), times, atol=1e-6)

    # Independent reference, unshifted FFT ordering, static field and unequal masses.
    axes = [a + np.arange(m) * h for a, m, h in zip(x0, n, dx)]
    x = np.meshgrid(*axes, indexing="ij", sparse=True)
    k = np.meshgrid(*(2*np.pi*np.fft.fftfreq(m, h) for m, h in zip(n, dx)),
                    indexing="ij", sparse=True)
    kinetic = sum(p**2/(2*m) for p, m in zip(k, np.repeat(masses, dims)))
    r2 = sum(v**2 for v in x)
    potential = 0.25 * r2
    if dims == [1, 1]:
        potential += 0.15 * sum(q * v for q, v in zip(charges, x))
    dv = np.prod(dx)
    initial = np.exp(-0.5 * r2)
    initial /= np.sqrt((initial**2).sum() * dv)
    psi = initial.astype(complex)
    if d == 1:
        mask = x[0] >= 1.0
    elif len(dims) == 1:
        mask = r2 > 1.0
    else:
        mask = (sum(a**2 for a in x[:dims[0]]) > 1) & (sum(a**2 for a in x[dims[0]:]) > 1)
    survival, ion, signal = [], [], []
    half = np.exp(-0.01j * potential)
    for _ in times:
        for _ in range(3):
            psi = half * np.fft.ifftn(np.fft.fftn(half * psi) * np.exp(-0.02j * kinetic))
        survival.append(abs(np.vdot(initial, psi) * dv)**2)
        ion.append((abs(psi[mask])**2).sum() * dv)
        signal.append(psi[tuple(m//2 for m in n)])

    actual = wave(out / "final.hdf5", "Position")
    assert_allclose(actual, psi, atol=1e-5)
    assert_allclose(wave(out / "time_evol/psi_x/psi_x_4.hdf5", "Position"), actual)
    momentum = wave(out / "time_evol/psi_p/psi_p_4.hdf5", "Momentum")
    dp = np.prod(2*np.pi/(np.array(n)*dx))
    assert_allclose((abs(momentum)**2).sum()*dp, 1, atol=3e-5)
    with h5py.File(out / "survival_prob.hdf5") as f:
        assert_allclose(f["probability"][:], survival, atol=3e-5)
        assert_allclose(f["time"][:], times, atol=1e-6)
    with h5py.File(out / "ioniz_prob.hdf5") as f:
        assert_allclose(f["ioniz_prob_0"][:], ion, atol=1e-5)
        assert_allclose(f["t"][:], times, atol=1e-6)
    with h5py.File(out / "time_fft.hdf5") as f:
        freq = np.arange(-2, 3)
        assert_allclose(f["energy"][:], freq*2*np.pi*27.211385/(5*0.06), rtol=2e-6)
        assert_allclose(f["psi_fft_re"][:] + 1j*f["psi_fft_im"][:],
                        np.fft.fft(signal)[-freq], atol=5e-5)
    print(name, "max |delta psi| =", np.max(abs(actual-psi)))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for parts in ([1], [2], [1, 1], [3], [2, 2]):
            check(Path(tmp), parts)
