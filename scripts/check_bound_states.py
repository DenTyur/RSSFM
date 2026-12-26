"""Integration test for the Rust binaries. Run after building release targets."""
import h5py
import numpy as np
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target/release"


def call(exe, cfg, directory, expect_success=True):
    path = directory/"job.toml"
    path.write_text(cfg)
    r = subprocess.run([BIN/exe, "--config", path], cwd=directory, capture_output=True, text=True)
    if expect_success:
        assert r.returncode == 0, (r.stderr, r.stdout)
    else:
        assert r.returncode != 0 and "grid mismatch" in r.stderr, r.stderr


def read(path):
    with h5py.File(path) as f:
        w = f["WaveFunction"]
        return w["psi_re"][:].astype(float) + 1j*w["psi_im"][:].astype(float)


def check(d, solver, tmp):
    n = 48 if d == 1 else 28
    dx = 14/n
    expr = "0.5*x0^2" if d == 1 else "0.5*x0^2 + 0.72*x1^2"
    common = f"""
[grid]
x0 = {[-7.0]*d}
dx = {[dx]*d}
n = {[n]*d}
["atomic potential"]
expression = "{expr}"
"""
    call("run_bound_states", common+f"""
[states]
solver = "{solver}"
count = 3
[output]
directory = "levels"
""", tmp)
    files = sorted((tmp/"levels").glob("state_*.hdf5"))
    assert len(files) == 3
    phi = np.array([read(p) for p in files])
    with h5py.File(files[1]) as h:
        dv = np.prod(h["Xspace/dx"][:].astype(float))
    # Nontrivial complex bra and ket. At t0 the expected populations
    # are 1/4 and 3/4. The conjugate of the second bra supplies -i.
    ket = 0.5*phi[0] + np.sqrt(0.75)*phi[1]
    for name, state in [("ket",ket),("bra",1j*phi[1])]:
        with h5py.File(tmp/(name+".hdf5"),"w") as w, h5py.File(files[0]) as ref:
            ref.copy("Xspace",w)
            w["WaveFunction/psi_re"] = state.real
            w["WaveFunction/psi_im"] = state.imag
    run = f'solver = "{solver}"\n' + common + f"""
["initial state"]
hdf5_file = "ket.hdf5"
[time]
t0 = 0.25
dt = 0.00390625
nt = 12
n_steps = 2
[projections]
files = ["levels/state_000.hdf5","bra.hdf5","levels/state_002.hdf5"]
labels = ["0","i*1","2"]
individual_plots = true
[output]
directory = "result"
save_final_hdf5 = true
[[particles]]
dim = {d}
mass = 1.0
charge = -1.0
"""
    call(f"run{d}d",run,tmp)
    out = tmp/"result"
    with h5py.File(out/"projections.hdf5") as h:
        t = h["time"][:]
        assert len(t)==13 and t[0]==0.25 and t[-1]==0.34375
        p = h["population"][:]
        assert p.shape==(13,3)
        amp = h["amplitude_re"][:] + 1j*h["amplitude_im"][:]
        assert np.allclose(amp[0],[0.5,-1j*np.sqrt(0.75),0.],atol=2e-7)
        assert np.max(abs(p-[0.25,0.75,0.])) < 2e-5
        assert np.allclose(p,abs(amp)**2,atol=1e-14)
        final = read(out/"final.hdf5")
        direct = np.array([np.vdot(b,final)*dv for b in [phi[0],1j*phi[1],phi[2]]])
        assert np.max(abs(amp[-1]-direct))<2e-7
        assert np.max(abs(h["norm_sq"][:]-1))<2e-5
        for name in ("projections.png","projection_001.png"):
            assert (out/name).read_bytes()[:8]==b"\x89PNG\r\n\x1a\n"
        print(d,solver,"max drift",np.max(abs(p-[0.25,0.75,0.])))
    with h5py.File(tmp/"bra.hdf5","r+") as h:
        h["Xspace/x0"][0] += 1.
    call(f"run{d}d",run.replace('"result"','"rejected"'),tmp,False)


if __name__=="__main__":
    for dim in (1,2):
        for method in ("ssfm","crank_nicolson"):
            with tempfile.TemporaryDirectory() as tmp:
                check(dim,method,Path(tmp))
