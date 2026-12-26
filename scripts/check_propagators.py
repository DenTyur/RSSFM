"""Integration tests for the four release binaries. No Python time evolution."""
import os
import subprocess
import tempfile
from pathlib import Path
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARTICLES = ((1,), (2,), (1, 1), (3,), (2, 2))


def wave(path):
    with h5py.File(path) as h:
        w = h["WaveFunction"]
        assert w.attrs['time'] == 0.5
        return w["psi_re"][:].astype(float) + 1j*w["psi_im"][:].astype(float)


def run(dims, solver, count, block, cached=False, snapshot=False):
    d = sum(dims)
    # Coupling is explicitly nonseparable for the two-particle tests.
    v = " + ".join(f"0.5*x{i}^2" for i in range(d))
    if len(dims) == 2:
        v += f" + 0.1/sqrt(1+(x{dims[0]}-x0)^2)"
    particles = "".join(f"""
[[particles]]
dim = {j}
charge = {-1.0+i*0.25}
mass = {1.0+i*0.5}
""" for i, j in enumerate(dims))
    header = 'solver = "crank_nicolson"' if solver == "CN" else ''
    config = f"""{header}
phase_cache = "{'cached' if cached else 'direct'}"
[grid]
x0 = {[-6.0]*d}
dx = {[0.75]*d}
n = {[16]*d}
["initial state"]
gaussian_width = 1.0
["atomic potential"]
expression = "{v}"
["external field"]
pulse_shape = "UnipolarPulse"
amplitude = 0.8
omega = "PI"
x_envelop = 30.0
[time]
t0 = 0.0
dt = {0.5/count}
n_steps = {block}
nt = {count//block}
[output]
directory = "out"
save_wavefunctions_hdf5 = {str(snapshot).lower()}
save_final_hdf5 = true
{particles}
"""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base/"test.toml").write_text(config)
        subprocess.run([ROOT/f"target/release/run{d}d", "--config", "test.toml"],
                       cwd=tmp, check=True, stdout=subprocess.DEVNULL,
                       env={**os.environ, "RAYON_NUM_THREADS": "2"})
        psi = wave(base/"out/final.hdf5")
        assert abs(np.sum(abs(psi)**2)*0.75**d-1) < 1e-4
        if snapshot:
            snap = base/"out/time_evol"
            assert np.array_equal(wave(snap/"psi_x/psi_x_0.hdf5"), psi)
            mom = wave(snap/"psi_p/psi_p_0.hdf5")
            ref = np.fft.fftshift(np.fft.fftn(psi))*(0.75/np.sqrt(2*np.pi))**d
            assert np.linalg.norm(mom-ref)/np.linalg.norm(ref) < 2e-5
        return psi


if __name__ == "__main__":
    print("particles,solver,order,block_l2,snapshot_l2,cache_l2")
    for dims in PARTICLES:
        for method in ("SSFM", "CN"):
            samples = [run(dims, method, k, k) for k in (4,8,16)]
            a,b,c = samples
            distance = lambda x,y: np.linalg.norm(x-y)*0.75**(sum(dims)/2)
            order = np.log2(distance(a,b)/distance(b,c))
            block = distance(b,run(dims,method,8,1))
            snap = distance(b,run(dims,method,8,8,snapshot=True))
            cache = distance(b,run(dims,method,8,8,cached=True)) if method=="SSFM" else None
            print("+".join(map(str,dims)), method, round(order,4), block, snap,
                  cache if cache is not None else "", sep=",", flush=True)
            assert 1.8 < order < 2.2
            assert block < 2e-5 and snap < 1e-7
            assert cache is None or cache < 2e-5
