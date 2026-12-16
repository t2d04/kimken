# Microscopy Hackathon 3
## University of Florida Site

Jiyun Song, Jeonghyeon Kim, Kelechi Kenneth Anosike

# Challenge 3.8: Autonomous TEM/STEM Alignment (Roberto dos Reis, Northwestern University)

## Challenge:
Develop an autonomous approach for TEM focus and astigmatism correction, and STEM probe-corrector tuning using Ronchigrams

# Our solution: Directional Phase Probing (DPP Lite)

**How bent stripes reveal lens errors in a microscope**

This is our entry for MIC HACK 3, the International Machine Learning for Microscopy Hackathon (15–17 Dec 2026). It runs on the [TEM-view](https://github.com/Advanced-EM/TEM-view/tree/54f8bba11a448ea0872020695580ede2923d27b8) digital twin at 200 kV.

The function `align(tem, task)` in [`submission3.py`](submission3.py) aligns both the TEM objective lens and the STEM probe corrector. It works only from the images it acquires and the commands it sets.

![Simulated Ronchigrams with straight stripes (no error), tilted stripes (extra astigmatism) and bent stripes (horizontal coma)](figures/stripes_tilt_bend.png)

## Results

| | TEM (`tem-focus-stig`) | STEM (`corrector-ronch`) |
|---|---|---|
| Score on seeds 1–200 | **100** in all 200 runs | **100** in all 200 runs |
| Frames per run, on average (budget) | **2.00** (60) | **7.84** (150) |
| Time per run (limit) | about 2 s (120 s) | about 2 s (300 s) |
| Largest phase error, in units of π/4 | 0.002 | 0.68 (full score up to 1) |

**Leaderboard score (mean of both tasks): 100.** These numbers come from the official `evaluate.py`, re-run on 16 Dec 2026. The output is in [`results/`](results).

The team's own tests also added detector noise: shot noise at 2 electrons per pixel, detector blur, image jitter, missing pixels and readout noise. All 114 of those runs passed. TEM passed 54 of 54 with 26.59 frames on average, and STEM passed 60 of 60 with 41.10 frames on average (see [Robustness](#robustness)).

## Task details

| | TEM: `tem-focus-stig` | STEM: `corrector-ronch` |
|---|---|---|
| Hidden errors | Defocus and two-fold astigmatism | The ten corrector coefficients: C1, A1, B2, A2, C3 and A3 |
| What the code sees | 224 × 224 TEM images | 256 × 256 Ronchigrams (45 mrad aperture) |
| Goal | Scherzer focus (−65.8 nm) with no astigmatism | A flat phase inside 30 mrad |
| Budget | 60 frames, 120 s | 150 frames, 300 s |
| Score | 100 × (1 − *pe*/4), where *pe* is the phase error at the point resolution in units of π/4 | 100 while the largest phase inside 30 mrad stays within π/4, then falling off |

The microscope is sealed. The code may only call `set`, `aberrations` and `acquire`, and it uses only `numpy` and `scipy`. Final ranking uses secret seeds and averages the two tasks.

## How it works: STEM

### 1. A probe that turns the Ronchigram into stripes

Defocus *f* and two-fold astigmatism *A* add these phases across the beam directions (*x*, *y*):

$$\phi_\text{defocus} = \frac{\pi}{\lambda}\,f\,(x^2+y^2), \qquad \phi_\text{astigmatism} = \frac{\pi}{\lambda}\,A\,(x^2-y^2)$$

When *A* = *f* the *y*² terms cancel, and the added phase varies along *x* only:

$$\phi = \frac{\pi}{\lambda}\,2f\,x^2$$

Rays that share the same *x* then sample nearly the same spot on the film, so the Ronchigram becomes a set of straight stripes. We call this setting a **directional phase probe**.

![Defocus alone and astigmatism alone give speckle. Matched together they give straight stripes](figures/stripes_form.png)

### 2. Lens errors tilt or bend the stripes

With no remaining error, the brightness stays constant along each stripe. Extra astigmatism tilts the stripes and coma bends them (figure at the top). Any error therefore shows up as brightness that changes **along** a stripe.

### 3. The brightness slope measures the phase curvature

At every pixel, the code measures the brightness slope along the stripe direction *t*. Two frames with tiny opposite probe offsets, *e* = ±0.4 nm, show how strongly each pixel responds:

$$g_t \approx \frac{I_+ - I_-}{2e\,t}$$

The response across the stripes, $g_s$, comes from the spatial derivative across them. Each aberration mode *j* has a known phase pattern $B_j$. Its curvature then predicts the slope:

$$\frac{\partial I}{\partial t} \approx \sum_{j=1}^{10} a_j \left( g_s\,\frac{\partial^2 B_j}{\partial s\,\partial t} + g_t\,\frac{\partial^2 B_j}{\partial t^2} \right)$$

### 4. Rotating the probe separates the errors

Seen from one direction, some modes look alike: defocus and astigmatism, for example, give matching maps. That view pins down only 8 of the 10 coefficients. After the probe turns by 54° the maps differ, so two directions together determine all ten.

### 5. Fitting all ten coefficients at once

The measured slopes **b** and the ten response maps (the columns of *J*) give a weighted least-squares problem:

$$\mathbf{a}^\ast = \arg\min_{\mathbf{a}} \sum_i w_i \left[b_i - (J\mathbf{a})_i\right]^2 \quad\Longrightarrow\quad \left(J^\mathsf{T} W J\right)\mathbf{a} = J^\mathsf{T} W\,\mathbf{b}$$

**Worked example.** We added +260.00 nm of horizontal coma to the simulation. The controller was not told this value. Two probe directions gave 22,688 slopes, and the fit recovered **+259.98 nm**. On the same data, the weighted residual is 37.91 at a trial value of +100 nm and falls to 2.17 at the best fit.

![Measured slopes, model prediction and residuals, with the weighted residual plotted against trial coma](figures/least_squares_fit.png)

### 6. The opposite correction straightens the stripes

The code applies the negative of every estimated coefficient. In the example that is −259.98 nm of coma, after seven frames in total. The same probe then gives straight stripes, and with the probe off the centre of the Ronchigram is uniform.

![Bent stripes before correction, straight stripes after, and a uniform Ronchigram with the probe off](figures/correction.png)

### The STEM controller, step by step (`correct`)

1. **Start (3 frames).** The code takes three frames with small A1 offsets 120° apart. High-frequency differences between the frames show whether the data are noisy. On clean data, one robust fit of the triplet gives a first estimate of all ten coefficients (`_probe_start`, `_coarse_triplet`).
2. **Directional pairs (2 frames each).** It uses up to four probe directions, starting at 17.8° and 71.8°. Each takes two frames with the ±0.4 nm offsets.
   - The first two use the bent-stripe equations above (`_transverse_system`).
   - Later ones compare whole stripe profiles (`line_system`).
   - All pairs feed one least-squares system. Built-in checks stop the loop once the fit has converged, usually after two or three pairs. That makes 7 or 9 frames in total, and 11 in 2 of 200 runs.
3. **Noisy data, or a supplied chromatic profile.** The code switches to the full DPP route with repeated frames (`capture`, `dual`, `lines`).
4. **Applying the result.** Defocus is rounded to the 0.1 nm knob step, and a small C3 offset cancels the rounding error. If the budget runs out, the last complete update is kept. If anything fails, every knob returns to zero.

## How it works: TEM

The TEM branch (`correct_tem`) uses the same directional idea in Fourier space:

1. **Two directional probes (2 frames).** Each adds −12 nm of defocus plus an equal astigmatism along one axis, at 0° and at 60°. Each probe therefore adds phase along one direction only.
2. **Removing the specimen.** The two complex image spectra are combined so that the specimen's own phase cancels (weak-phase model). What remains is twice the unknown lens phase.
3. **Directional defocus.** Along each direction θ, the code reads the defocus from the ring phase. It then fits the pattern below with robust weighted least squares:

$$D(\theta) = f + A\cos\big[2(\theta-\alpha)\big]$$

4. **Full image fit.** On the same two images, one thin phase-and-absorption specimen has to explain both images through the complete objective pupil. This refines *f*, *A* and *α* (`_refine`).
5. **Fallback.** If that fit has not clearly converged, the code adds the third probe direction. For noisy images it also takes repeated frames (`_repeat_series`, `_average_tem`).
6. **Correction.** The code sets the lens to the opposite of the estimate.

## Robustness

The team also tested the code with simulated detector noise:
- shot noise at 2 electrons per pixel;
- detector blur, image jitter, missing pixels and readout noise.

| Mode | Noise tests | Passed | Frames per run, on average |
|---|---|---|---|
| TEM | 6 conditions × 3 source profiles × 3 runs | 54/54 | 26.59 |
| STEM | 12 conditions × 5 runs | 60/60 | 41.10 |

With noise, the code detects the problem itself and spends more frames. The team's own 400 standard runs also all passed, on its own set of 200 cases per task. They used 2.00 TEM frames and 8.01 STEM frames on average.

![The same TEM and STEM frames before and after adding shot noise](figures/robustness.png)

## Run it

Set up the hackathon kit ([Advanced-EM/TEM-view-hackathon-2026](https://github.com/Advanced-EM/TEM-view-hackathon-2026)) as its README describes: TEM-view at the pinned commit and Node 20 or later. Then run this from the kit folder:

```bash
python challenges/02-auto-alignment/evaluate.py path/to/submission3.py --seeds 1-20 --out results.json
```

Add `--task tem-focus-stig` or `--task corrector-ronch` to run a single task. Calling `align(tem, task, precision=True)` adds extra STEM fits, at the cost of more frames.

## Code map (`submission3.py`)

| Part | Functions |
|---|---|
| Entry point | `align` |
| TEM | `correct_tem`, `tem_phase_probes`, `_phase_pairs`, `_demodulate`, `_directional_estimate`, `_refine`, `_repeat_series`, `_average_tem`, `_TEMCamera` |
| STEM start | `_probe_start`, `_initial_stig`, `_coarse_triplet` |
| STEM directional pairs | `stem_phase_probe`, `_directional_series`, `_transverse_system`, `line_system`, `curvature`, `_spatial_gradient` |
| STEM noisy route | `capture`, `dual`, `projective`, `lines` |
| Safety and knobs | `correct`, `Camera`, `bound`, `adjust` |

## How we got here

| Version | Leaderboard | TEM frames | STEM frames |
|---|---|---|---|
| Kit baseline (`baseline_submission.py`; leaves the corrector as found) | 46.8 (seeds 1–10) | 8–12 | 0 |
| First entry: CTF fit with bias correction, speckle-shift fit and flatness search | ≈ 99.6 (TEM 99.1, STEM 100; seeds 1–10) | 8–12 | 75 |
| DPP, first version | 100 (seeds 1–20) | 3 | 15 |
| **DPP Lite, final (`submission3.py`)** | **100 (seeds 1–200)** | **2** | **7.84 on average** |

DPP Lite keeps full marks with fewer frames. The cost is a smaller safety margin in STEM. The median phase error rose from about 0.03 to about 0.2 (in units of π/4). That is still well under the limit of 1, and the largest in our 200 runs was 0.68.

## Repository layout

```
README.md                 this page
submission3.py            final entry (DPP Lite): align(tem, task)
presentation_1.pptx       slides, with speaker notes
figures/                  the images on this page, exported from the slides
results/                  evaluate.py output for submission3.py, seeds 1–200
baseline_submission.py    the kit's baseline (by Roberto dos Reis)
evaluate.py               the kit's evaluator (by Roberto dos Reis)
submission_template.py    the kit's submission template
```

## Limitations

- All results come from TEM-view simulations. They do not guarantee the same outcome on a real instrument, on the private test seeds or under other kinds of noise.
- The image models follow TEM-view's image formation, including its thin phase-and-absorption specimen. A real microscope would need its own calibration.

## Acknowledgements

TEM-view and the alignment challenge are by Roberto dos Reis (Advanced-EM). We thank the MIC HACK 3 organizers.
