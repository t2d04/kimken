"""Replay 54 TEM and 60 STEM detector tests outside the DPP controller.

The DPP team supplies the detector model and case selection. TEM-view and
the official alignment evaluator are by Roberto dos Reis (Advanced-EM).
Each trial uses the official evaluator's isolation, time and frame limits.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter, fourier_shift

POLICY = Path(__file__).resolve().parents[1] / "submission.py"
KIT = "8cc3755640e0c2b881a4c56113390a2a989ed2cc"
SIMULATOR = "54f8bba11a448ea0872020695580ede2923d27b8"
TEM, STEM = "tem-focus-stig", "corrector-ronch"

PROFILES = {
    "narrow": dict(Cc=.65, dE=.35, dVV=.5e-6, dII=.3e-6),
    "generic200": dict(Cc=1.2, dE=.7, dVV=1.e-6, dII=.5e-6),
    "wide": dict(Cc=2.4, dE=.7, dVV=1.e-6, dII=.5e-6),
}
TESTS = {
    "blur": dict(blur=.55, shot=120),
    "jitter": dict(jitter=.22, shot=150),
    "mixed": dict(shot=100, read=.03, row=.015, column=.015, flat=.02, colour=.02,
                  gain=.025, spike=.001, dead=.001, speckle=.02),
    "shot10000": dict(shot=10000),
    "shot100": dict(shot=100),
    "shot10": dict(shot=10),
    "faint": dict(shot=2),
    "combined": dict(read=.02, row=.02, column=.015, colour=.03, gain=.04, flat=.035,
                     dead=.002, spike=.0015, jitter=.13, shot=100, pedestal=.02),
    "spikes": dict(spike=.015, dead=.002, read=.04),
    "missing": dict(missing=.003, blackout=[1, 2, 5], shot=85),
    "periodic": dict(periodic=.07, shot=110),
    "pink": dict(pink=.07, shot=90),
    "dead_lines": dict(lines=2, shot=110),
}


def randomized_tem(seed, salt):
    """Draw a reproducible detector configuration and specimen translation."""
    u = random.Random(salt * 2**32 + seed*2).uniform
    return dict(shot=round(10**u(1, 3)), read=u(.01, .06), colour=u(0, .035),
                row=u(0, .018), column=u(0, .018), gain=u(.01, .05), flat=u(.005, .045),
                speckle=u(0, .05), spike=u(0, .0025), dead=u(0, .0025), jitter=u(.03, .19),
                pedestal=u(0, .04), blur=u(.15, .5), quantum=u(.001, .015),
                shift=u(-75, 75), shift_y=u(-40, 40))


class Detector:
    """Applies electron counting statistics and sensor errors to each frame."""
    def __init__(self, m, cfg, noise_seed):
        self._scope = m
        self.cfg = cfg
        self.rng = np.random.default_rng(noise_seed)
        self.gainmap = self.defects = None
        self.columns = None
        self.perturbed = 0
        self.used = 0

    def __getattr__(self, key):
        return getattr(self._scope, key)

    def corrupt(self, arr):
        self.perturbed += 1
        rng, c = self.rng, self.cfg
        a = arr.astype(float)
        shape = a.shape
        if c.get("jitter"):
            delta = rng.normal(0, c["jitter"], 2)
            a = fft.ifft2(fourier_shift(fft.fft2(a), delta)).real
        if c.get("blur"):
            a = gaussian_filter(a, c["blur"])
        if c.get("flat"):
            if self.gainmap is None:
                self.gainmap = rng.normal(1, c["flat"], shape)
            a *= self.gainmap
        if c.get("gain"):
            a *= rng.normal(1, c["gain"])
        if c.get("shot"):
            a = rng.poisson(np.maximum(a, 0)*c["shot"]) / c["shot"]
        if c.get("speckle"):
            a *= rng.normal(1, c["speckle"], shape)
        if c.get("read"):
            a += rng.normal(0, c["read"], shape)
        if c.get("colour"):
            field = gaussian_filter(rng.standard_normal(shape), 1.3)
            a += c["colour"]*field/field.std()
        if c.get("row"):
            a += rng.normal(0, c["row"], (shape[0], 1))
        if c.get("column"):
            a += rng.normal(0, c["column"], (1, shape[1]))
        if c.get("pink"):
            # Isotropic 1/f power spectrum with zero DC.
            x, y = np.meshgrid(fft.fftfreq(shape[1]), fft.fftfreq(shape[0]))
            band = 1/np.sqrt(np.maximum(np.hypot(x, y), 1/shape[0]))
            band[0, 0] = 0.0
            field = fft.ifft2(fft.fft2(rng.standard_normal(shape))*band).real
            a += c["pink"] * field/field.std()
        if c.get("periodic"):
            y, x = np.indices(shape)
            a += c["periodic"]*np.sin(2*np.pi*(x/15 + y/39 + 0.13*self.used))
        if c.get("lines"):
            if self.columns is None:
                self.columns = rng.choice(shape[1], size=c["lines"], replace=False)
            a[:, self.columns] = 0
        if c.get("missing"):
            a[rng.random(shape) < c["missing"]] = np.nan
        if c.get("spike"):
            ix = rng.random(shape) < c["spike"]
            a[ix] = rng.choice([0.0, 6.0], size=ix.sum())
        if c.get("dead"):
            if self.defects is None:
                self.defects = rng.random(shape) < c["dead"]
            a[self.defects] = 0.0
        if c.get("pedestal"):
            a += c["pedestal"]*rng.uniform(0.5, 1.5)
        if c.get("quantum"):
            a = np.rint(a/c["quantum"])*c["quantum"]
        if self.used in c.get("blackout", []):
            a[:] = 0.0
        return a.astype(arr.dtype)

    def acquire(self, steps=None):
        frame = self._scope.acquire(steps)
        self.used += 1
        for key in ("image", "pattern"):
            if key in frame.arrays:
                if key == "pattern" and frame.arrays[key].shape != (256, 256):
                    raise ValueError("Unexpected Ronchigram size")
                frame.arrays[key] = self.corrupt(frame.arrays[key])
        # No access to a separate clean diffractogram in noise tests.
        frame.arrays.pop("diffractogram", None)
        return frame


def run_job(job):
    import evaluate as official  # From the challenge checkout selected in main.

    task, profile, case, seed, salt = job
    cfg = randomized_tem(seed, salt) if case == "random" else TESTS[case]
    code = int.from_bytes(sha256((task + case).encode()).digest()[:4], "little")
    noise_seed = [salt, seed, code]
    with official.tk.connect() as m:
        if task == TEM:
            m.set_profile({**m.profile(), **PROFILES[profile]})
        m.set(kV=200)
        info = m.challenge(task, seed=seed)
        try:
            if cfg.get("shift"):
                m.move(dx_nm=cfg["shift"], dy_nm=cfg["shift_y"])
            camera = Detector(m, cfg, noise_seed)
            budget = official.BUDGET[task]
            public = dict(id=task, task=info["task"], target=info["target"], budget=budget)
            used, error = official.run_episode(camera, str(POLICY), public, budget, official.TIME_S[task])
            if error or not 0 < used <= budget or used != camera.used or used != camera.perturbed:
                raise RuntimeError(f"Trial failed {job}: {error or 'inconsistent frame counts'}")
            metrics = m.score()
            row = dict(group="fresh" if task == TEM else "STEM", profile=profile, supplied=False,
                       case=case, seed=seed, used=used, score=metrics["score"],
                       metrics=metrics, config=cfg, noise_seed=noise_seed)
            if task == STEM:
                row.update(perturbed=camera.perturbed, error=error)
            return row
        finally:
            m.end_challenge()


def panels():
    # Keep the same three TEM scenes for each condition across all source profiles.
    tem = ("blur", "jitter", "mixed", "random", "shot10", "faint")
    stem = ("shot10000", "shot100", "shot10", "faint", "mixed", "jitter",
            "combined", "spikes", "missing", "periodic", "pink", "dead_lines")
    yield "tem_noise.json", "fresh", [
        (TEM, p, c, 982401 + 3*i + j, 770501)
        for p in PROFILES for i, c in enumerate(tem) for j in range(3)]
    yield "stem_noise.json", "stem", [
        (STEM, "200kV", c, 1853011 + 5*i + j, 803909)
        for i, c in enumerate(stem) for j in range(5)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True, help="TEM-view-hackathon-2026 checkout")
    parser.add_argument("--simulator", type=Path, required=True, help="TEM-view checkout")
    parser.add_argument("--out", type=Path, default=Path("replay"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    for path, expected in ((args.kit, KIT), (args.simulator, SIMULATOR)):
        actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True)
        if actual.strip() != expected:
            parser.error(f"Expected revision {expected} in {path}.")
    sys.path.insert(0, str(args.kit.resolve() / "challenges" / "02-auto-alignment"))
    os.environ["TEMVIEW_ROOT"] = str(args.simulator.resolve())
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    args.out.mkdir(parents=True, exist_ok=True)
    digest = sha256(POLICY.read_bytes()).hexdigest()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, panel, jobs in panels():
            rows = []
            for row in pool.map(run_job, jobs):
                rows.append(row)
                if len(rows) % 10 == 0:
                    print(f"{name}: {len(rows)}/{len(jobs)} trials complete", flush=True)
            if sha256(POLICY.read_bytes()).hexdigest() != digest:
                raise RuntimeError("The controller changed during evaluation.")
            data = dict(submission_sha256=digest, panel=panel, episodes=rows)
            (args.out / name).write_text(json.dumps(data, indent=1, allow_nan=False) + "\n", encoding="utf-8")
            passed = sum(r["metrics"]["success"] for r in rows)
            frames = mean(r["used"] for r in rows)
            print(f"{name}: {passed}/{len(rows)} passed, {frames:.2f} mean frames", flush=True)


if __name__ == "__main__":
    main()
