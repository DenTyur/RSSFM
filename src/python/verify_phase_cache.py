"""Run RSSFM twice on the same input and compare its HDF5 output."""
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import subprocess

import h5py
import numpy as np
from verify_evolution import launch, wave, ROOT


def config(dims, potential, steps=3, field=True):
    d = sum(dims)
    # Different origins, lengths and masses, matching steps for each pair.
    n = [12, 10, 8, 6][:d]
    dx = ([0.5, 0.625, 0.75][:dims[0]]) * len(dims)
    region = [[-1.0 - i/8, 1.5 + i/8] for i in range(d)]
    raw = f"""
[grid]
x0 = {[-m*h/2 + i*0.125 for i,(m,h) in enumerate(zip(n,dx))]}
dx = {dx}
n = {n}
[time]
t0 = 0.125
dt = 0.02
n_steps = {steps}
nt = 6
["initial state"]
gaussian_width = 1.1
["atomic potential"]
{potential}
["absorbing potential"]
model = "absorbing_potential_{d}d_asim"
region = {region}
alpha = 0.3
["ionization probabilities r_surfaces"]
r_surf = [1.0, 1.5]
save_plot = false
["time fft"]
point = {[0.0]*d}
save_plot = false
["survival probability"]
save_plot = false
[output]
directory = "unused"
save_final_hdf5 = true
save_wavefunctions_hdf5 = true
stride = 5
"""
    if field:
        raw += """
["external field"]
pulse_shape = "UnipolarPulse"
amplitude = 0.45
omega = 5.0
x_envelop = 2.0
"""
    for i, size in enumerate(dims):
        raw += f"""
[[particles]]
dim = {size}
mass = {1.0 + 1.5*i}
charge = {-1.0 + 1.75*i}
"""
    return raw


def compare(root, dims, name, raw, expected, mode="cached"):
    direct = launch(root, dims, raw, name + "_direct")
    cached = launch(root, dims, f'phase_cache = "{mode}"\n' + raw, name)
    summary = (cached / "output.log").read_text().splitlines()[0]
    assert f"phase_cache={expected} " in summary, summary
    check = subprocess.check_output(
        [ROOT / f"target/release/run{sum(dims)}d", "--config", root / (name+".toml"), "--parse-only"],
        cwd=root, text=True)
    assert summary + " wave_bytes=" in check, (summary, check)
    worst = 0.
    for path in [direct / "final.hdf5", *direct.glob("time_evol/*/*.hdf5")]:
        rep = "Momentum" if path.name.startswith("psi_p") else "Position"
        a, b = wave(path, rep), wave(cached / path.relative_to(direct), rep)
        error = np.linalg.norm(a-b) / np.linalg.norm(a)
        assert error < 1e-5, (name, path, error)
        worst = max(worst, error)
    for filename in ["ioniz_prob", "survival_prob", "time_fft"]:
        with h5py.File(direct / (filename+".hdf5")) as a, h5py.File(cached / (filename+".hdf5")) as b:
            assert set(a) == set(b)
            for key in a:
                np.testing.assert_allclose(a[key][()], b[key][()], rtol=1e-5, atol=5e-6)
    print(f"{name:18} max relative L2 = {worst:.3e}   {summary}")
    return int(re.search(r"phase_table_bytes=(\d+)", summary)[1])


def main(root):
    for d in (1, 2, 3):
        r2 = "+".join(f"x{i}^2" for i in range(d))
        raw = config([d], f'expression = "-1/sqrt({r2}+1)"')
        compare(root, [d], f"single_{d}d", raw, "single")
    for dims in ([1], [1, 1]):
        raw = config(dims, 'expression = "-1/sqrt(x0^2+1)"', field=False)
        raw += """
["external field"]
pulse_shape = "ConstantField1D"
amplitude = 0.035
"""
        compare(root, dims, f"dc_{len(dims)}d", raw, "pair" if len(dims)==2 else "single")
    for d in (1, 2):
        dims = [d, d]
        raw = config(dims, f'model = "br_2e{d}d"', steps=1, field=False)
        compare(root, dims, f"br_2e{d}d", raw, "pair")
        # Odd dependence on r2-r1 detects swapped particle/difference indices.
        expr = f"0.2*x0^2-0.1*x{d} + sin(x{d}-x0)"
        if d == 2:
            expr += "+0.15*x0*x1 + cos(x2*x3) + sin((x1-x3)*(x2-x0))"
        raw = config(dims, f'expression = "{expr}"')
        size = compare(root, dims, f"analytic_2e{d}d", raw, "pair", "auto")
        if d == 2:
            entries = 2*(12*10 + 8*6 + 19*15) + 2*(12+10+8+6)
            assert size in [8*entries, 16*entries], size
        for label, bad in [
            ("coupled", raw.replace(expr, f"x0*x{d}")),
            ("spacing", raw.replace("dx = [0.5", "dx = [0.375")),
            ("radial", raw.replace("d_asim", 'd').replace("region =", "radius_absorber = 1.0\n#")),
        ]:
            tag = f"{label}_{d}"
            launch(root, dims, 'phase_cache = "cached"\n'+bad, tag+"_error", True)
            compare(root, dims, tag, bad, "direct", "auto")
    example = ROOT / "src/scenarios/params/evolution/cached_4d.toml"
    raw = example.read_text().replace('phase_cache = "cached"', '')
    out = launch(root, [2,2], raw, "example_direct")
    other = launch(root, [2,2], example.read_text(), "example_pair")
    a,b = [wave(path/"final.hdf5", "Position") for path in (out,other)]
    error = np.linalg.norm(a-b)/np.linalg.norm(a)
    assert error < 2e-5, error
    print(f"cached_4d.toml     final relative L2 = {error:.3e}")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        main(Path(tmp))
