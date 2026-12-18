# Directional Phase Probing (DPP)

**MIC HACK 3 · University of Florida Site**  
International Machine Learning for Microscopy Hackathon · 15–17 December 2026  
Jiyun Song, Jeonghyeon Kim, Kelechi Kenneth Anosike 

**Challenge 3.8 · Autonomous TEM/STEM Alignment**  
Challenge by Roberto dos Reis, Northwestern University

[Presentation](presentation.pdf) · [Submission](submission.py) · [Results](#results) · [Run the tests](#run-the-tests)

**How much should we adjust a lens when a stripe bends?** We make a known change to the lens, measure the image response and use it to estimate the unknown aberrations. In STEM we measure brightness changes along stripes in a Ronchigram. In TEM we compare the Fourier spectra of two images taken with different probe directions.

![Simulated Ronchigrams showing straight stripes after alignment, tilted stripes with astigmatism and bent stripes with horizontal coma](figures/stripes_tilt_bend.png)

## Results

DPP scored **100/100 in all 400 standard trials** with the official TEM-view evaluator running locally at 200 kV. The [presentation](presentation.pdf) and [standard trial records](results/official_dpp.json) cover the same 200 seeds per mode (1–10, 641501–641590 and 941761–941860). DPP also passed [all 114 additional noise tests](#robustness).

| Standard trials | TEM | STEM |
|---|---:|---:|
| Trials scoring 100/100 | 200/200 | 200/200 |
| Mean frames per alignment | **2.00** | **8.01** |
| Frame budget | 60 | 150 |
| Mean runtime in the saved runs | 1.10 s | 1.42 s |
| Time limit | 120 s | 300 s |
| Largest phase error across trials, in units of π/4 | 0.002 | 0.71 |

Every TEM trial used two frames. STEM used seven frames in 102 trials, nine in 95 trials and eleven in three trials. That gives **1,602 frames across 200 STEM trials**, or **8.01 frames per alignment**. The competition uses private seeds for the final ranking.

## Task details

| | TEM (`tem-focus-stig`) | STEM (`corrector-ronch`) |
|---|---|---|
| Hidden errors | Defocus and twofold astigmatism | Ten real coefficients across C1, A1, B2, A2, C3 and A3 |
| Images | 224 × 224 TEM images | 256 × 256 Ronchigrams with a 45 mrad aperture |
| Goal | Scherzer focus (−65.8 nm) with no astigmatism | A flat phase inside 30 mrad |
| Scoring | The evaluator rounds 100 × max(0, 1 − *pe*/4), where *pe* is the phase error at point resolution in units of π/4. | The score is 100 for a maximum phase error of at most π/4 inside 30 mrad and falls as the error increases. |

The entry point [`align(tem, task)`](submission.py) uses acquired images, pixel calibration, public task settings and its own lens commands. It calls only `set`, `aberrations` and `acquire` on the microscope. Its only external Python dependencies are NumPy and SciPy.

## How DPP works in STEM

### 1. Form straight stripes

Let *x* and *y* be small beam angles along the axes of twofold astigmatism. Defocus *f* and astigmatism *A* add two phase terms, where $\lambda$ is the electron wavelength.

$$
\phi_{\text{defocus}} = \frac{\pi}{\lambda}\,f\,(x^2+y^2), \qquad \phi_{\text{astigmatism}} = \frac{\pi}{\lambda}\,A\,(x^2-y^2)
$$

When *A* = *f*, the *y*² terms cancel. The added phase varies only along *x*.

$$
\phi = \frac{\pi}{\lambda}\,2f\,x^2
$$

Rays with the same *x* sample nearly the same spot on the film. With small residual aberrations, the Ronchigram shows approximately straight stripes. We call this lens setting a **directional phase probe**.

![Defocus alone and astigmatism alone give speckle. Matched together they give straight stripes](figures/stripes_form.png)

### 2. Measure how lens errors disturb the stripes

In an aligned image, brightness stays nearly constant along each stripe away from the aperture edge. In the opening example, astigmatism tilts the stripes and horizontal coma bends them. A fixed detector column then crosses bright and dark bands. DPP measures this change in brightness along the expected stripe direction.

### 3. Connect brightness slopes to phase curvature

Let *s* run across the stripes and *t* along them. We acquire two frames $I_+$ and $I_-$ with opposite transverse settings $+e$ and $-e$, where $e=0.4$ nm. Their difference estimates the local response along *t*.

$$
g_t \approx \frac{I_+ - I_-}{2e\,t}
$$

Near *t* = 0 this division amplifies noise. The fit excludes that central band and the outer aperture region. The gradient across the stripes supplies the response $g_s$. For each aberration *j*, $B_j$ is its known reduced path pattern and $a_j$ is its unknown strength. The second derivatives of those patterns predict the measured slope.

$$
\frac{\partial I}{\partial t} \approx \sum_{j=1}^{10} a_j \left( g_s\,\frac{\partial^2 B_j}{\partial s\,\partial t} + g_t\,\frac{\partial^2 B_j}{\partial t^2} \right)
$$

### 4. Rotate the probe to separate the errors

One direction constrains eight independent combinations of the ten coefficients in this model. For example, defocus and one component of astigmatism can produce proportional response maps. Turning the probe by **54°** changes which combinations we can observe. With sufficient image contrast, the two directions together constrain all ten coefficients.

### 5. Fit all ten coefficients at once

Each pixel supplies a measured brightness slope $b_i$. The ten columns of $J$ describe how each aberration affects that slope. We choose the coefficient vector $\mathbf{a}$ that minimizes the weighted sum of squared residuals. The weights $w_i$ give more influence to reliable measurements.

$$
\mathbf{a}^\ast = \arg\min_{\mathbf{a}} \sum_i w_i \left[b_i - (J\mathbf{a})_i\right]^2 \quad\Longrightarrow\quad \left(J^\mathsf{T} W J\right)\mathbf{a} = J^\mathsf{T} W\,\mathbf{b}
$$

**Worked example.** We added +260.00 nm of horizontal coma without giving the controller that value. The two directions supplied 11,344 slopes each, for **22,688 measurements**. The weighted sum of squared residuals fell from 37.91 at a trial value of +100 nm to 2.17 at the best fit of **+259.98 nm**.

![Measured slopes, model prediction and residuals, with the weighted sum of squared residuals plotted against trial coma](figures/least_squares_fit.png)

### 6. Apply the opposite correction

After seven frames the controller applied −259.98 nm of horizontal coma. The same probe then produced straight stripes. In the rightmost image we kept the correction and removed the temporary defocus and astigmatism used to create the stripes. The center looks nearly uniform. The three diagnostic images were acquired separately from the seven alignment frames.

![Bent stripes before correction, straight stripes after correction and a nearly uniform center with the test phase off](figures/correction.png)

### The STEM acquisition sequence

1. **Initial estimate, three frames.** On clean data the controller applies three small A1 offsets. The physical astigmatism axes are approximately **4°, 64° and 124°**, spaced by **60°**. For an axis angle $\theta$, the A1 coefficient vector is proportional to $(\cos 2\theta,\sin 2\theta)$, so those settings are **120° apart in coefficient space**. High-frequency differences between the first two frames help estimate noise. A robust fit of the triplet gives the first estimate of all ten coefficients (`_probe_start`, `_coarse_triplet`).
2. **Directional measurements, two frames per direction.** The first two probe axes are 17.8° and 71.8°. The 54° turn helps separate coefficients that give similar responses in the first direction. Each pair uses opposite transverse settings (`_transverse_system`). If needed, up to two further pairs constrain the fit using whole stripe profiles (`line_system`). The controller accounts for the lens changes between pairs and checks the residuals before stopping.
3. **Noise and chromatic spread.** When the images are noisy or a calibrated focal spread is supplied, the controller adjusts the probe strength and the number of repeated exposures (`capture`, `dual`, `lines`).
4. **Final setting.** The defocus control has a 0.1 nm step. A small C3 adjustment minimizes the largest phase error from rounding over the target disk. If the frame budget runs out, the controller keeps the last complete update. On other acquisition or fitting errors, it resets the correction commands to zero.

## How DPP works in TEM

The TEM branch (`correct_tem`) looks for directional changes in Fourier rings.

1. **Take two images.** The controller combines −12 nm of defocus with a matching twofold astigmatism term along probe axes of 0° and 60°.
2. **Separate lens phase from specimen phase.** In the weak-phase model, both spectra carry the same specimen phase. The controller forms two weighted combinations of the spectra, then multiplies one by the complex conjugate of the other. This cancels the specimen phase. Subtracting the known phase terms leaves twice the unknown lens phase.
3. **Fit directional focus.** The radial change in phase gives the effective defocus at each angle $\theta$. A weighted fit separates mean defocus *f*, astigmatism magnitude *A* and axis $\alpha$.

$$
D(\theta) = f + A\cos\big[2(\theta-\alpha)\big]
$$

4. **Refine the estimate.** A thin specimen model with phase and absorption must explain both images through the objective pupil. The fit refines the three lens parameters using the same two frames (`_refine`).
5. **Check and correct.** If the fit is uncertain, the controller can add a third direction at 120° or repeat noisy measurements (`_repeat_series`, `_average_tem`). It then corrects the estimated errors relative to Scherzer focus.

## Robustness

We ran **114 additional simulations** with a detector model that alters frames before the controller receives them. The table counts trials that met the evaluator’s success criterion without execution errors. Repeated exposures count toward the frame budget.

| Mode | Test design | Passed | Mean frames | Results |
|---|---|---:|---:|---|
| TEM | 6 detector conditions × 3 source profiles × 3 runs | **54/54** | 26.59 | [TEM records](results/tem_noise.json) |
| STEM | 12 detector conditions × 5 runs | **60/60** | 41.10 | [STEM records](results/stem_noise.json) |

The tests cover shot noise, readout noise, blur, jitter and detector faults. The TEM profiles also vary chromatic focal spread. The example below shows shot noise at a nominal **2 electrons per pixel**. We used this condition in 9 TEM and 5 STEM trials.

![The same TEM and STEM frames before and after adding shot noise at 2 electrons per pixel](figures/robustness.png)

## Run the tests

Use Python 3.10 or later with NumPy and SciPy, Git and Node.js 20 or later. Run the commands from this repository's root. The [challenge kit](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc) and [TEM-view simulator](https://github.com/Advanced-EM/TEM-view/tree/54f8bba11a448ea0872020695580ede2923d27b8) are separate Git checkouts. The commands below assume both are next to this repository.

```bash
KIT="../TEM-view-hackathon-2026"
export TEMVIEW_ROOT="../TEM-view"
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026.git "$KIT"
git -C "$KIT" checkout 8cc3755640e0c2b881a4c56113390a2a989ed2cc
git clone https://github.com/Advanced-EM/TEM-view.git "$TEMVIEW_ROOT"
git -C "$TEMVIEW_ROOT" checkout 54f8bba11a448ea0872020695580ede2923d27b8
```

If you already have both pinned checkouts, set `KIT` and `TEMVIEW_ROOT` to their paths and skip cloning. Use the evaluator inside the kit so it can import `temview_kit`. On first use the kit applies its supplied patches to the simulator.

```bash
mkdir -p replay
EVALUATOR="$KIT/challenges/02-auto-alignment/evaluate.py"
SEEDS="1-10,641501-641590,941761-941860"
python "$EVALUATOR" submission.py --seeds "$SEEDS" --out replay/official_dpp.json
```

The [saved results](results/official_dpp.json) retain the controller hash and timings from the presentation run. The only change to `submission.py` since that run is a function docstring. A full replay matched the scores, frame counts, success flags and optical metrics for every task and seed. Runtimes vary by machine and workload.

For a quick check, use `--seeds 3`. Add `--task tem-focus-stig` or `--task corrector-ronch` for a single mode. The optional `precision=True` argument to `align` requests additional STEM fits. The reported results use the default settings.

To reproduce the additional detector tests, run the [noise test script](tools/replay_noise.py) in the same shell. It writes `tem_noise.json` and `stem_noise.json` to `replay/` and prints the pass counts and mean frames.

```bash
python tools/replay_noise.py --kit "$KIT" --simulator "$TEMVIEW_ROOT" --out replay --workers 3
```

## Code map

| Component | Functions in [`submission.py`](submission.py) |
|---|---|
| Entry point | `align` |
| TEM | `correct_tem`, `tem_phase_probes`, `_phase_pairs`, `_demodulate`, `_directional_estimate`, `_refine`, `_repeat_series`, `_average_tem`, `_TEMCamera` |
| STEM initialization | `_probe_start`, `_initial_stig`, `_coarse_triplet` |
| STEM directional pairs | `stem_phase_probe`, `_directional_series`, `_transverse_system`, `line_system`, `curvature`, `_spatial_gradient` |
| STEM noise handling | `capture`, `dual`, `projective`, `lines` |
| Lens settings and limits | `correct`, `Camera`, `bound`, `adjust` |

The repository also includes the kit’s [baseline](baseline_submission.py), [submission template](submission_template.py) and [evaluator](evaluate.py) for reference. Submit [`submission.py`](submission.py) for the alignment challenge.

## Limitations

These results describe TEM-view simulations at 200 kV. Real instruments require calibration of the detector, lens response and source spread. The models assume a sufficiently structured, stable specimen. Performance on a physical microscope, private competition seeds and other noise conditions remains unverified.

## Acknowledgements

Roberto dos Reis (Advanced-EM, Northwestern University) developed TEM-view and the alignment challenge. We thank the MIC HACK 3 organizers.
