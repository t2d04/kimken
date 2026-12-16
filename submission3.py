"""Directional Phase Probing Lite (DPP Lite) for autonomous TEM and STEM alignment.

Call align(tem, task) with the restricted TEM-view microscope.

The only microscope operations are set, aberrations and acquire. DPP uses
measured intensities and pixel calibration without a stored specimen library.
Default optics and crop match the 200 kV TEM-view 3.8 TEM task.
"""
from itertools import combinations

import numpy as np
from scipy import fft, ndimage as ndi, optimize, signal


_LAMBDA = 12.2643 / np.sqrt(200000 * (1 + 0.978476e-6 * 200000))  # angstrom
_RAD = np.pi * 10 * _LAMBDA  # phase per nm per inverse angstrom squared


def _tem_optics(profile):
    """Return spherical aberration in A, convergence in rad, focal RMS in nm."""
    p = {} if profile is None else profile
    cs = float(p.get('CsUnc', 1.2)) * 1e7
    semi = float(p.get('convTEM', 0.08)) * 1e-3
    if 'sigma_nm' in p:
        rms = float(p['sigma_nm'])
    else:
        cc, width, voltage, current = [float(p.get(k, v)) for k, v in (
            ('Cc', 1.2), ('dE', .7), ('dVV', 1e-6), ('dII', .5e-6))]
        values = np.array([cc, width, voltage, current])
        if not np.isfinite(values).all() or np.min(values) < 0:
            raise ValueError("Invalid 200 kV source parameters")
        rel = (510998.95 + 200000) / (510998.95 + 100000)
        rms = 1e6 * cc * rel * np.linalg.norm([width / (2.355 * 200000), voltage, 2 * current])
    if not np.isfinite([cs, semi, rms]).all() or min(semi, rms) < 0:
        raise ValueError("Invalid objective or source calibration")
    return cs, semi, float(rms)


def tem_phase_probes(h=-12., offset_deg=0.):
    """Return three directional phase probes with axes 60 degrees apart."""
    angles = 2 * np.deg2rad(offset_deg + np.arange(3) * 60.)
    return h * np.stack((np.ones(3), np.cos(angles), np.sin(angles)), axis=1)


def _frequency_grid(n, pixel, cs):
    freq = fft.fftfreq(n, pixel)
    x, y = np.meshgrid(freq, freq)
    r2 = x*x + y*y
    basis = _RAD * np.stack((r2, x*x - y*y, 2*x*y))
    spherical = 0.5 * np.pi * cs * _LAMBDA**3 * r2**2
    return basis, spherical


def _apply_tem(scope, setting):
    df, ax, ay = setting
    if not np.isfinite(setting).all():
        raise ValueError("Nonfinite lens setting")
    scope.set(defocus_nm=float(np.round(np.clip(df, -150., 150.), 1)))
    angle = np.degrees(np.arctan2(ay, ax)) % 360 / 2
    scope.aberrations(A1=(float(np.hypot(ax, ay)), float(angle)))


class _TEMCamera:
    def __init__(self, scope, budget):
        self.scope = scope
        self.budget = min(int(budget), 60)
        self.used = 0
        self.pixel = None

    def read(self, setting):
        _apply_tem(self.scope, setting)
        for _ in range(min(self.budget - self.used, 5)):
            self.used += 1
            shot = self.scope.acquire()
            pix = float(shot.calibration['pixel_A'])
            if not np.isfinite(pix) or pix <= 0:
                raise ValueError("Missing pixel calibration")
            if self.pixel is not None and not np.isclose(pix, self.pixel):
                raise ValueError("Pixel calibration changed during the TEM probe series")
            self.pixel = pix
            frame = np.array(shot.image, dtype=np.float32, copy=True)
            if frame.shape != (224, 224):
                raise ValueError("Expected the TEM-view 224 by 224 TEM camera")
            ok = np.isfinite(frame)
            if not ok.all():
                if ok.mean() < .95:
                    continue
                frame[~ok] = np.median(frame[ok])
            flux = frame.mean(dtype=np.float64)
            if flux > 0 and frame.std() > 1e-6 * flux:
                frame /= np.float32(flux)
                # Isolated saturated pixels can dominate short, noisy series.
                # Interpolate sparse extremes only. Keep real count zeros
                # when the image is in the shot-limited regime.
                bad = (frame > 4.8) | (frame == 0.)
                if np.any(frame > 4.8) and bad.mean() < .035:
                    good = (~bad).astype(np.float32)
                    fill = ndi.gaussian_filter(frame*good, .8)
                    norm = ndi.gaussian_filter(good, .8)
                    frame[bad] = fill[bad] / np.maximum(norm[bad], 1.e-6)
                    frame /= frame.mean(dtype=np.float64)
                return frame
        raise RuntimeError("No usable TEM frame within the remaining budget")


def _phase_pairs(spectra, phases):
    """Construct a doubled phase without dividing by any transfer zero.

    For a pair with phases u+p and u-p, the cosine and sine channels
    have the same complex specimen factor times sin(2p). Conjugating
    the second channel removes the unknown phase of that factor.
    """
    result = np.zeros(spectra.shape[1:], dtype=np.complex128)
    for i, j in combinations(range(len(spectra)), 2):
        p = .5 * (phases[i] - phases[j])
        cosine = (spectra[i] - spectra[j]) * np.cos(p)
        sine = (spectra[i] + spectra[j]) * np.sin(p)
        z = (cosine + 1j*sine) * np.conj(cosine - 1j*sine)
        energy = np.abs(cosine)**2 + np.abs(sine)**2
        result += z * np.exp(-1j * (phases[i] + phases[j])) * np.sin(2*p)**2 / (energy + 4.)
    return result


def _demodulate(images, pixel, settings, target, cs):
    n = images.shape[-1]
    taper = np.hanning(n)
    spectra = fft.fft2((images - 1.) * np.outer(taper, taper))
    basis, spherical = _frequency_grid(n, pixel, cs)
    r2 = basis[0] / _RAD
    band = (r2 > .115**2) & (r2 < .465**2) & (fft.fftfreq(n)[:, None] > 0)
    b = basis[:, band]
    known = settings @ b + spherical[band] + target * b[0]
    return _phase_pairs(spectra[:, band], known), b


def _directional_estimate(images, pixel, settings, target, cs, trace=None):
    """Fit radial phase slopes, then the three coefficients in physical units."""
    z, b = _demodulate(images, pixel, settings, target, cs)
    count, period = 96, 768
    # Each direction gives one peak at df + ax cos(2 theta) + ay sin(2 theta).
    direction = np.arctan2(b[2], b[1])
    sector = np.rint(direction * (count / (2*np.pi))).astype(int) % count
    radial = np.rint(b[0] * (period / np.pi)).astype(int)
    grid = np.zeros((count, period), complex)
    np.add.at(grid, (sector, radial), z)
    candidates = np.arange(-200, 201)
    response = fft.fft(grid).real[:, candidates]
    theta = 2 * np.pi * np.arange(count) / count
    matrix = np.stack((np.ones(count), np.cos(theta), np.sin(theta)), axis=1)
    peaks = candidates[response.argmax(1)]
    energy = np.maximum(response.max(1), 0.)**2
    if energy.max() <= 1.e-12:
        raise ValueError("Insufficient directional contrast")
    x = np.zeros(3)
    for width in [np.inf, 22., 10., 5., 4.]:
        w = energy / (1. + ((matrix @ x - peaks) / width)**2)
        x = np.linalg.solve((matrix.T*w) @ matrix, (matrix.T*w) @ peaks)
    if trace is not None:
        trace['directional_nm'] = x.tolist()
        trace['angular_peaks_nm'] = peaks.tolist()
        trace['angular_weights'] = (energy / energy.max()).tolist()

    def mismatch(t):
        a = z * np.exp(-2j * (t @ b))
        return -a.real.mean(), -2. * (b @ a.imag) / len(z)

    result = optimize.minimize(mismatch, x, method='BFGS', jac=True,
                               options={'gtol': 1e-6, 'maxiter': 45})
    confidence = -result.fun / (len(settings) * (len(settings)-1) / 2)
    return result.x, float(confidence)


def _pupils(b, spherical, pixel_settings, optics):
    """Full complex pupils including the temporal and spatial envelopes."""
    cs, semi, sigma = optics
    chi = np.einsum("ij,jxy->ixy", pixel_settings, b) + spherical
    r2 = b[0] / _RAD
    factor = 10. * pixel_settings[:, 0, None, None] + cs * _LAMBDA**2 * r2
    log_envelope = -.5 * (sigma*b[0])**2 - (np.pi*semi)**2 * r2 * factor**2
    return np.exp(log_envelope - 1j*chi).astype(np.complex64)


def _linear_transfer(pupil):
    # Symmetrize at the discrete Nyquist lines as well.
    a = -pupil.imag
    return a + np.roll(a[:, ::-1, ::-1], (1, 1), axis=(1, 2))


def _screen(phase, absorption):
    """TEM-view thin phase/absorption relation and its log-amplitude slope."""
    v = np.clip(phase * .8, 0, .995)
    loss = 1.25*np.arctanh(v)
    wave = np.exp(1j*phase - absorption * loss)
    slope = -absorption * ((v > 0) & (v < .995)) / (1. - v*v)
    return wave, slope, loss


def _projected_step(raw, field, s, power, b, weights, absorb=None):
    """Remove the shared phase-object direction independently at each frequency."""
    g = fft.fft2(2. * field.imag)
    g[:, 0, 0] = 0
    # A change of object phase is parallel to s in the weak-object model.
    g -= s * ((s*g).sum(0) / np.maximum(power, 1.e-7))
    w = weights * power / (power + .12)
    strength = w * (g.real**2 + g.imag**2).sum(0)
    rhs = w * (g.real * raw.real + g.imag * raw.imag).sum(0)
    gram = np.einsum('ixy,jxy,xy->ij', b, b, strength)
    source = np.einsum('ixy,xy->i', b, rhs)
    if absorb is not None:
        absorb -= s * ((s*absorb).sum(0) / np.maximum(power, 1.e-7))
        norm = np.sum(w * (np.abs(absorb)**2).sum(0), dtype=float)
        cross = w * (g.conj()*absorb).real.sum(0)
        off = np.einsum('ixy,xy->i', b, cross)
        gram = np.block([[gram, off[:, None]], [off[None, :], np.array([[norm]])]])
        source = np.append(source, np.sum(w * (absorb.conj()*raw).real.sum(0), dtype=float))
    if not np.isfinite(gram).all() or np.linalg.cond(gram) > 1.e5:
        raise ValueError("Insufficient independent aberration information")
    return np.linalg.solve(gram, source)


def _translations(data, reference):
    """Fit small shifts from the imaginary cross spectrum, in detector pixels."""
    n = data.shape[-1]
    u = 2*np.pi*fft.fftfreq(n).astype(np.float32)
    x, y = np.meshgrid(u, u)
    spectra = fft.fft2(data)
    cross = spectra * fft.fft2(reference).conj()
    # The measured cross-power keeps uncorrelated shot noise out of the Hessian.
    band = (x*x + y*y < 2.5**2)
    def sum2(a):
        return a.sum((-1, -2), dtype=np.float64)
    phase = np.zeros_like(cross.real)
    shifts = np.zeros((len(data), 2))
    for _ in range(3):
        sample = cross * np.exp(-1j*phase) * band
        xx, xy, yy = [sum2(sample.real * v) for v in (x*x, x*y, y*y)]
        ax, ay = [sum2(sample.imag * v) for v in (x, y)]
        det = xx*yy - xy*xy
        dt = np.column_stack([yy*ax-xy*ay, xx*ay-xy*ax])
        dt /= np.maximum(det[:, None], 1.)
        shifts += np.clip(dt, -.4, .4)
        phase = np.einsum('ij,jxy->ixy', shifts.astype('f'), np.stack([x, y]))
    return shifts


def _translate(data, offsets):
    u = 2*np.pi*fft.fftfreq(data.shape[-1]).astype(np.float32)
    x, y = np.meshgrid(u, u)
    phase = np.einsum('ij,jxy->ixy', offsets.astype('f'), np.stack([x, y]))
    return fft.ifft2(fft.fft2(data) * np.exp(-1j * phase)).real


def _lap(a, axis):
    return np.roll(a, 1, axis) + np.roll(a, -1, axis) - 2.*a


def _filter(a, spread):
    if spread <= 0.:
        return a
    temp = a + spread * _lap(a, -1)
    return temp + spread * _lap(temp, -2)


def _detector_direction(phase, wave, slope, pupil, field, ideal, spread, inside):
    """Profile the object along the inverse of a common three-tap blur.

    d[D_b F(phi)]/db at fixed phi has a large specimen-like component.
    Transport phi in the opposite direction to cancel it to linear order.
    """
    n = phase.shape[0]
    freq = 2.*np.cos(2.*np.pi*fft.fftfreq(n).astype('f'))-2.
    inv = freq / (1.+spread*freq)
    dphase = -fft.ifft2(fft.fft2(phase) * (inv[:, None]+inv)).real
    du = fft.ifft2(fft.fft2(wave*(1j+slope)*dphase) * pupil)[inside]
    dx = _lap(ideal, -1)
    der = dx + _lap(ideal, -2) + 2.*spread*_lap(dx, -2)
    der += _filter(2.*(du*field.conj()).real, spread)
    return der, dphase


def _variance_step(wave, slope, pupil, field, b0, s, power, padded, blur=None):
    """Profile the chromatic envelope against a compensating specimen phase.

    For v = sigma_f**2, dH/dv = -b0**2 H/2. Remove the exit-wave
    change parallel to the local phase tangent before propagation.
    This exposes the nonlinear amplitude information left in the series.
    """
    tangent = wave * (1j+slope)
    loss = fft.ifft2(fft.fft2(wave) * (.5*b0**2))
    dphase = (tangent.conj()*loss).real / np.maximum(abs(tangent)**2, 1.e-7)
    dw = fft.ifft2(fft.fft2(tangent*dphase - loss) * pupil)
    response = 2.*(dw * field.conj()).real
    image = np.abs(field)**2
    response -= image * (response.sum((1,2))/image.sum((1,2)))[:,None,None]
    g = fft.fft2(response)
    g -= s * ((s*g).sum(0) / np.maximum(power, 1.e-7))
    w = power / (power + .12)
    r = fft.fft2(padded)
    if blur is not None:
        # Project out the detector derivative in addition to specimen phase.
        u = fft.fft2(blur)
        u -= s * ((s*u).sum(0) / np.maximum(power, 1.e-7))
        cross = np.sum(w * (u.conj()*g).real.sum(0), dtype=float)
        denom = np.sum(w * (np.abs(u)**2).sum(0), dtype=float)
        g -= u * (cross / max(denom, 1.e-12))
    score = np.sum(w * (g.conj()*r).real.sum(0), dtype=float)
    norm = np.sum(w * (np.abs(g)**2).sum(0), dtype=float)
    noise = np.sum(w * (np.abs(r)**2).sum(0), dtype=float)
    return score/max(norm, 1.e-12), abs(score)/np.sqrt(max(norm*noise, 1.e-24)), dphase


def _refine(images, pixel, settings, initial, target, optics, iterations=54,
            noise=0., trace=None, infer_spread=False):
    """Alternate a screen update with a three-parameter projected correction.

    The screen is a nuisance variable. Only its ability to explain all measured
    intensities with a single physical transmission is used for calibration.
    """
    y = images.astype(np.float32, copy=False)
    m, c = y.shape[:2]
    n = 256
    edge = (n-c)//2
    inside = np.s_[:, edge:edge+c, edge:edge+c]
    b, spherical = _frequency_grid(n, pixel, optics[0])
    lens = np.asarray(initial, dtype=float).copy()
    z = settings + lens
    z[:, 0] += target
    h = _pupils(b, spherical, z, optics)
    b = b.astype(np.float32)
    s = _linear_transfer(h)
    power = (s*s).sum(0)
    absorption = .04
    phase = np.zeros((n, n), np.float32)
    padded = np.zeros((m, n, n), np.float32)
    dual = np.zeros((m, n, n), np.complex64)
    window = signal.windows.tukey(c, .22).astype(np.float32)
    taper = np.outer(window, window)
    r2 = b[0] / _RAD
    spatial = -(np.pi*optics[1])**2 * r2
    focus = 10.*z[:, 0, None, None] + optics[0]*_LAMBDA**2*r2
    # High spatial frequencies of the fitted screen become noise dominated
    # for electron-limited data. Soften those contributions in the lens solve.
    weights = 1./(1.+(r2/.36)**4) if noise > .16 else np.ones_like(r2)
    laplace = 2.*np.cos(2.*np.pi*fft.fftfreq(n).astype('f'))-2.
    velocity = 0.
    sharp = optics[2] < 2.3
    step = .30 if sharp else (.34 if m <= 3 else .44)
    ridge = (.28 if sharp else (.235 if m <= 3 else .16)) * m
    if sharp:
        iterations += 24
    elif m <= 3:
        iterations += 15
    # Shots with a common blind detector pixel do not measure intensity.
    mask = np.all(y == 0., axis=0)
    if mask.any():
        y = y.copy()
        y[:, mask] = 1.
    y0 = y
    shifts = np.zeros((m, 2))
    spread = 0.
    variance = optics[2]**2
    adapting = False
    detector = m >= 6 and .001 < noise < .125
    residuals = []
    penalty = None
    for i in range(iterations + (72 if infer_spread and m <= 3 else 48)):
        if i >= iterations and spread < .04:
            break
        phase -= phase.mean()
        wave, slope, loss = _screen(phase, absorption)
        full = fft.ifft2(fft.fft2(wave) * h)
        field = full[inside]
        ideal = np.abs(field)**2
        model = _filter(ideal, spread)
        if detector and i in (7, 14, 23, 35):
            adjust = _translations(y, model)
            adjust -= adjust.mean(0)
            if np.max(abs(adjust)) > .018:
                shifts = np.clip(shifts + adjust, -.85, .85)
                y = _translate(y0, shifts)
        if mask.any():
            model[:, mask] = 1.
        gain = (model*y).sum((1, 2)) / (model*model).sum((1, 2))
        difference = y / gain[:, None, None] - model
        if mask.any():
            difference[:, mask] = 0.
        if detector and i >= 14 and i % 3 == 2:
            dg, dphi = _detector_direction(phase, wave, slope, h, field, ideal, spread, inside)
            scaled = (difference * dg * taper).sum() / max((dg**2 * taper).sum(), 1.e-6)
            # Under strong temporal damping, noisy residuals can look like
            # detector blur. Penalize small blur estimates in proportion to
            # the noise variance. Bound the penalty gradient for real blur.
            shrink = 0.
            if variance > 16. and i >= 20:
                # Let a well-resolved mean support real detector blur.
                strength = np.clip((noise-.07)/.01, 0., 1.)
                shrink = strength * 10.*noise**2*min(spread, .08)
            move = float(np.clip(.93*scaled - shrink, -.035, .035))
            if spread + move < .006:
                move = -spread
            move = min(move, .18 - spread)
            spread += move
            phase += move * dphi
            difference -= move * dg
        if noise > .16 and i >= 9:
            # Stabilized inverse-variance weights for electron counts.
            difference /= (.70 + .30 * model)
        # The unobserved border never contributes to the residual.
        dual[inside] = field * _filter(difference, spread)
        adjoint = fft.ifft2((fft.fft2(dual) * h.conj()).sum(0)) * wave.conj()
        grad = 2. * (adjoint.imag + slope * adjoint.real)
        if i == 12 and m >= 6 and variance > 15. and noise > .01:
            # Roughness penalty for a noisy, temporally attenuated screen.
            penalty = min(.009, .06*noise) * (r2/.20)**4
        rhs = fft.fft2(grad)
        preconditioner = power + ridge
        if penalty is not None:
            rhs -= penalty * fft.fft2(phase)
            preconditioner += penalty
        velocity = .40*velocity + step * fft.ifft2(rhs / preconditioner).real
        phase += velocity
        if (i+1) % 3:
            continue
        padded[inside] = taper * difference
        rms = float(np.sqrt(np.mean(difference[:, 20:-20, 20:-20]**2)))
        residuals.append(rms)
        jac_field = full
        if spread > 0.:
            mtf = 1.+spread*laplace
            weights = np.outer(mtf, mtf)
            jac_field = _filter(full, spread)
        absorb = None
        if m <= 3 and i >= 17:
            # A fourth column lets a clean pair or triplet identify weak absorption
            # separately from the radial lens phase. Remove the flux mode.
            du = fft.ifft2(fft.fft2(-wave*loss) * h)
            sensitivity = 2.*(du * full.conj()).real
            sensitivity -= np.abs(full)**2 * (sensitivity.mean((1,2))/model.mean((1,2)))[:,None,None]
            absorb = fft.fft2(sensitivity)
        correction = _projected_step(fft.fft2(padded), jac_field, s, power, b, weights, absorb)
        if absorb is not None:
            absorption = float(np.clip(absorption + .8*correction[3], 0., .10))
        delta = np.clip(1.34 * correction[:3], -2., 2.)
        lens += delta
        if infer_spread and m >= 6 and i == 11:
            # Use a band-limited screen for the noisy variance derivative.
            # Orthogonalize against an independent detector-blur derivative
            # before changing the temporal envelope. Do this once, before
            # the detector spread is refined, to avoid amplifying count noise.
            dg, _ = _detector_direction(phase, wave, slope, h, field, ideal, spread, inside)
            blur = np.zeros_like(padded)
            blur[inside] = dg*taper
            smooth = fft.ifft2(fft.fft2(phase)/(1.+(r2/.40**2)**4)).real
            other, ds, _ = _screen(smooth, absorption)
            result = fft.ifft2(fft.fft2(other)*h)
            dv, corr, dphase = _variance_step(other, ds, h, result, b[0], s, power, padded, blur)
            if trace is not None:
                trace['noisy_projection'] = [float(dv), float(corr)]
            if abs(dv) > 4. and corr > .01:
                gain_v = 1.6 + min(.60, 11.*noise**2)
                if dv < 0.:
                    gain_v = 1.
                move = np.clip(gain_v*dv, -variance, 28.)
                variance += move
                # A narrower inferred profile raises the high-frequency
                # transfer. Restore the stable update for this bandwidth.
                if variance < 2.3**2:
                    step, ridge = .30, .28*m
                    iterations += 24
                phase += move*dphase
                h *= np.exp(-.5*move*b[0]**2)
        # Infer an effective chromatic width only on a well-resolved series.
        # A weak projection is consistent with noise, so keep the nominal width.
        follow_up = adapting and i % 9 == 8 and i <= iterations - 15
        if infer_spread and m <= 3 and (i == 35 or follow_up):
            dv, corr, dphase = _variance_step(wave, slope, h, full, b[0], s, power, padded)
            if i == 35 and abs(dv) > .7 and corr > .22:
                adapting = True
                iterations += 72 if dv > 14. else 36
            if adapting:
                move = np.clip(variance + np.clip(1.35*dv, -9., 22.), 0., 100.) - variance
                variance += move
                phase += move*dphase
                h *= np.exp(-.5*move*b[0]**2)
                if trace is not None:
                    trace.setdefault('variance_steps', []).append([float(dv), float(corr), float(variance)])
        # Exact incremental pupil change for a quadratic aberration and
        # the focus-dependent illumination envelope. No extra exposures.
        dz = np.einsum('i,ixy->xy', delta, b)
        h *= np.exp(-1j*dz) * np.exp(spatial * (20.*focus + 100.*delta[0]) * delta[0])
        focus += 10.*delta[0]
        s = _linear_transfer(h)
        power = (s*s).sum(0)
    # Empirical finite-count corrections in nm. The nominal branch used
    # 24 development trials at 2 e/pixel. In the strong damping regime the
    # screen penalty changes the bias, so its small offset has opposite sign.
    bias = min(.02, .32 * noise**2) if noise > .16 else 0.
    if m >= 6 and abs(settings[:, 0].mean()) > 1.:
        # The low-dose pilot changed the working focus. Its images are not
        # included in the second inversion, which has different count bias.
        bias = 0.
    if penalty is not None:
        bias = -min(.03, .48*noise**2)
    lens[0] -= bias
    if trace is not None:
        trace['focal_rms_nm'] = float(np.sqrt(variance))
        trace['bias_nm'] = float(bias)
        trace['absorption'] = absorption
        trace['spread'] = spread
        trace['shift_px'] = float(abs(shifts).max())
        trace['residuals'] = residuals
        trace['last_step_nm'] = delta.tolist()
    return lens, residuals[-1]


def _repeat_series(camera, settings, first, target, optics, trace):
    """Allocate extra measurements according to repeat-frame noise."""
    series = [[x] for x in first]
    # One repeated command is enough for a first noise estimate. Give
    # the new orientations priority before averaging already known ones.
    series[0].append(camera.read(settings[0]))
    dif = (series[0][0] - series[0][1])/np.sqrt(2.)

    def estimate_noise(d):
        return float(np.sqrt(np.mean(np.minimum(abs(d), 2.4*np.quantile(abs(d), .9))**2)))

    noise = estimate_noise(dif)
    if noise > .155 and camera.budget - camera.used >= 5:
        for group, command in zip(series[1:], settings[1:]):
            group.append(camera.read(command))
        noise = estimate_noise(np.array([a-b for a, b in series])/np.sqrt(2.))
    count = max(1, min(10, int(np.ceil(62.*noise**2))))
    if noise > .40:
        count = 10
    if trace is not None:
        trace['frame_noise'] = noise
        trace['repeats_requested'] = count
    center = np.zeros(3)
    if noise > .50 and camera.budget - camera.used >= 24:
        # For strong defocus, delocalized contrast is lost at the crop edge.
        # Only then spend the first six frames on a coarse recentering pass.
        try:
            pilot, strength = _directional_estimate(
                np.mean(series, axis=1), camera.pixel, settings, target, optics[0])
        except (ValueError, np.linalg.LinAlgError):
            pilot, strength = np.zeros(3), 0.
        large = abs(target + pilot[0]) > 1.4*abs(target)
        reliable = strength > .055 and abs(pilot[0]) < 155. and np.linalg.norm(pilot[1:]) < 65.
        if large and reliable:
            center = -pilot
            center[0] = np.round(np.clip(center[0], -137., 137.), 1)
            series = [[], [], []]
            count = (camera.budget - camera.used)//6
        if trace is not None:
            trace['pilot_nm'] = pilot.tolist()
            trace['recenter_nm'] = center.tolist()
    settings = np.vstack((settings, tem_phase_probes(11., 30.))) + center
    series += [[], [], []]
    for rep in range(count):
        for group, command in zip(series, settings):
            if len(group) <= rep and camera.used < camera.budget:
                group.append(camera.read(command))
    if not all(series):
        raise RuntimeError("Not enough valid acquisitions")
    return series, settings, noise


def _average_tem(series, noise):
    """Align same-setting repeats, with bounded influence for isolated spikes."""
    means = []
    for group in series:
        stack = np.stack(group)
        if noise < .5:
            stack = np.clip(stack, -.8, 4.)
        if len(group) > 2:
            median = np.median(stack, axis=0)
            stack = np.where(abs(stack-median) > max(1., 9.*noise), median, stack)
        if len(group) > 1 and .001 < noise < .40:
            shifts = _translations(stack, stack.mean(axis=0))
            if abs(shifts).max() > .025:
                stack = _translate(stack, shifts)
        means.append(stack.mean(axis=0))
    return np.array(means), noise / np.sqrt(min(map(len, series)))


def correct_tem(tem, task, *, chromatic=None, trace=None):
    """Apply the correction and return initial errors (focus, A1x, A1y) in nm.

    With no supplied calibration the TEM series can update the nominal
    focal spread. A mapping with sigma_nm or source parameters fixes it.
    """
    if task['id'] != 'tem-focus-stig':
        raise ValueError("Expected a tem-focus-stig task")
    profile = task.get('chromatic') if chromatic is None else chromatic
    infer = profile is None or (isinstance(profile, str) and profile == 'auto')
    if not infer and not hasattr(profile, 'get'):
        raise ValueError("Expected a calibrated optics mapping or 'auto'")
    optics = _tem_optics(None if infer else profile)
    target = float(task['target']['df_true_nm'])
    camera = _TEMCamera(tem, task['budget'])
    if not np.isfinite(target):
        raise ValueError("Invalid target")
    if camera.budget < 2:
        raise ValueError("Two directional TEM acquisitions are required")
    try:
        commands = tem_phase_probes()
        # One complex cross-pair supplies a continuum of angular sectors.
        # Retain the two original commands so a third view can extend this
        # exact series if the pair is weak, inconsistent or poorly fitted.
        pair = commands[:2]
        data = np.stack([camera.read(k) for k in pair])
        pair_trace = {}
        use_pair = False
        try:
            first, strength = _directional_estimate(
                data, camera.pixel, pair, target, optics[0], pair_trace)
            enough = strength > .17 and abs(first[0]) < 152. and np.linalg.norm(first[1:]) < 60.
            if enough or (camera.used == camera.budget and strength > .04):
                lens, error = _refine(data, camera.pixel, pair, first, target, optics,
                                      iterations=78, trace=pair_trace, infer_spread=infer)
                pair_trace.update(initial_nm=first.tolist(), quality=strength,
                                  first_rms=error, estimated_nm=lens.tolist(), used=camera.used)
                converged = (error < .008 and np.linalg.norm(pair_trace['last_step_nm']) < .012
                             and np.linalg.norm(lens-first) < 5.)
                use_pair = np.isfinite(lens).all() and np.isfinite(error) and converged
        except (ValueError, np.linalg.LinAlgError):
            if camera.used == camera.budget:
                raise
        if use_pair:
            if trace is not None:
                trace.update(pair_trace)
            _apply_tem(tem, -lens)
            return lens
        if camera.used == camera.budget:
            raise ValueError("TEM pair unreliable and no budget for the third direction")
        if trace is not None:
            trace['pair'] = pair_trace
        data = np.concatenate((data, camera.read(commands[2])[None]))
        coarse, confidence = _directional_estimate(data, camera.pixel, commands, target, optics[0], trace)
        if trace is not None:
            trace['initial_nm'] = coarse.tolist()
            trace['quality'] = confidence
        if confidence < .04 and camera.budget - camera.used < 4:
            raise ValueError("Insufficient contrast and no budget for further probes")
        error = np.inf
        if confidence >= .21 or camera.budget - camera.used < 4:
            lens, error = _refine(data, camera.pixel, commands, coarse, target, optics,
                                  trace=trace, infer_spread=infer)
        if trace is not None:
            trace['first_rms'] = error if np.isfinite(error) else None
        if error > .012 and camera.budget - camera.used >= 4:
            groups, commands, frame_noise = _repeat_series(camera, commands, data, target, optics, trace)
            diagnostics = trace if trace is not None else {}
            for attempt in range(2):
                data, noise = _average_tem(groups, frame_noise)
                coarse, confidence = _directional_estimate(
                    data, camera.pixel, commands, target, optics[0], trace)
                if confidence < .04:
                    raise ValueError("Cannot identify TEM defocus from the image series")
                lens, error = _refine(data, camera.pixel, commands, coarse, target, optics,
                                      iterations=72, noise=noise, trace=diagnostics, infer_spread=infer)
                # With strong temporal damping, fewer frequencies carry
                # recoverable phase. Average enough frames for the detector
                # shift and blur fit to work at a lower noise level.
                least = min(map(len, groups))
                if attempt:
                    break
                target_count = least
                if least < 2 and diagnostics['spread'] > .07:
                    # Balance the initial unequal repeats for a blurred
                    # detector, keeping the per-setting mean near 7.5% RMS.
                    target_count = min(3, max(2, int(np.ceil((frame_noise/.075)**2))))
                if diagnostics['focal_rms_nm'] > 4.2:
                    target_count = max(target_count, min(10, int(np.ceil((frame_noise/.115)**2))))
                missing = sum(max(0, target_count-len(group)) for group in groups)
                if not missing or camera.budget-camera.used < missing:
                    break
                for repeat in range(1, target_count):
                    for group, command in zip(groups, commands):
                        if len(group) <= repeat:
                            group.append(camera.read(command))
        if not np.isfinite(error) or not np.isfinite(lens).all():
            raise ValueError("TEM inversion did not converge")
        if trace is not None:
            trace['used'] = camera.used
            trace['estimated_nm'] = lens.tolist()
        _apply_tem(tem, -lens)
        return lens
    except Exception:
        _apply_tem(tem, np.zeros(3))
        raise


# STEM alignment with directional phase probes
UNIT = np.array([1., 1., 1., .03, .03, .03, .03, .9, .9, .9])
STEP = 3.24/256.
AXIS = (np.arange(256) - 127.5)*STEP
X, Y = np.meshgrid(AXIS, AXIS)
R = np.hypot(X, Y)


def adjust(scope, path):
    p = path / UNIT

    def pair(i, k):
        a = complex(*p[i:i + 2])
        return abs(a), float(np.angle(a, deg=True)%360/k)
    scope.set(defocus_nm=float(np.round(p[0], 1)))
    scope.aberrations(A1=pair(1, 2), B2=pair(3, 1), A2=pair(5, 3),
                      Cs_um=float(p[7]), A3=pair(8, 4))


def stem_phase_probe(phi, d, e=0.):
    """Set a directional phase probe using defocus and twofold astigmatism.

    In axes rotated by phi radians, the reduced path is (d*s**2 + e*t**2)/2.
    The base probe has e = 0. Opposite small values of e measure the
    response along the transverse axis.
    """
    k = np.zeros(10)
    k[0] = (d + e)/2.
    k[1:3] = (d - e)/2.*np.array([np.cos(2*phi), np.sin(2*phi)])
    return k


def slopes(x, y):
    """Columns of the gradient for all ten reduced path coefficients."""
    x2, y2, xy = x*x, y*y, x*y
    return np.array([x, x, y, 3*x2 + y2, 2*xy, x2 - y2, 2*xy, x*(x2 + y2), x*(x2 - 3*y2), y*(3*x2 - y2)]), np.array(
        [y, -y, x, 2*xy, x2 + 3*y2, -2*xy, x2 - y2, y*(x2 + y2), y*(y2 - 3*x2), x*(x2 - 3*y2)])


def curvature(x, y):
    """Return the xx, xy, yy basis derivatives in detector coordinates."""
    a = np.ones_like(x)
    o = np.zeros_like(x)
    return (np.array([a, a, o, 6*x, 2*y, 2*x, 2*y, 3*x*x + y*y, 3*(x*x - y*y), 6*x*y]),
            np.array([o, o, a, 2*y, 2*x, -2*y, 2*x, 2*x*y, -6*x*y, 3*(x*x - y*y)]),
            np.array([a, -a, o, 2*x, 6*y, -2*x, -2*y, x*x + 3*y*y, 3*(y*y - x*x), -6*x*y]))


def capture(scope, k, phi, e, rep, r, blur, initial=None):
    """Wide capture range via three A1 settings, shared principle with method 1.

    The two demodulated components determine a local slope response. Spatial
    gradients give two equations for its product with the unknown Hessian.
    Split repeated exposures to estimate the contribution of detector noise.
    """
    k = k.copy()
    k[0] = np.round(k[0], 1)
    abc = np.arange(3)*2*np.pi/3 + phi
    frames = []
    for theta in abc:
        p = k.copy()
        p[1:3] += e*np.array([np.cos(theta), np.sin(theta)])
        if not frames and initial is not None:
            frames.append(np.array([initial]))
        else:
            frames.append(scope.take(p, rep))
    stack = np.stack(frames, axis=1)
    if blur:
        stack = ndi.gaussian_filter(stack, (0, 0, blur, blur))
    region = (R > .36)&(R < r)
    x, y = X[region], Y[region]
    a, b, c = curvature(x, y)

    def features(z):
        mean = z.mean(axis=0)
        stencil = np.array([-1, 9, -45, 0, 45, -9, 1])/(60*STEP)
        da, db = (np.array([np.cos(abc), np.sin(abc)]) @ (z[:, region]*2/(3*e)))
        gx = (x*da + y*db)/(x*x + y*y)
        gy = (x*db - y*da)/(x*x + y*y)
        dx, dy = [ndi.correlate1d(mean, stencil, axis=ax)[region] for ax in (1, 0)]
        return np.hstack([a*gx + b*gy, b*gx + c*gy]), np.hstack([dx, dy])
    q, v = features(stack.mean(axis=0))
    mat = q @ q.T
    rhs = q @ v
    if rep > 1:
        dq, dv = features(stack[:rep // 2].mean(axis=0) - stack[rep // 2:].mean(axis=0))
        frac = (rep // 2)*(rep - rep // 2)/(rep*rep)
        cross = dq @ dq.T
        for f in [.995, .97, .94, .90, .85, .8, .7, .5, 0.]:
            if np.linalg.eigvalsh(.89*mat - f*frac*cross)[0] > 0:
                break
        mat -= f*frac*cross
        rhs -= f*frac*dq @ dv
    return k, np.linalg.solve(mat, rhs)


def projective(scope, k, phi, d, e, rep=1, r=1.1, blur=1.):
    """Use the transverse derivative while the residual is too large for line averaging.

    The transverse derivative cancels the imposed curvature along s.
    Fit the two Hessian components H_st and H_tt times measured slope responses.
    A single orientation leaves some coefficients unconstrained.
    """
    k = k.copy()
    k[0] = np.round(k[0], 1)
    u, v = np.cos(phi), np.sin(phi)
    region = (abs(u*Y - v*X) > .29)&(R < r)
    x, y = X[region], Y[region]
    a, b, c = curvature(x, y)
    hst = (u*u - v*v)*b + u*v*(c - a)
    htt = v*v*a - 2*v*u*b + u*u*c

    def features(z):
        mean = z.mean(axis=0)
        stencil = np.array([1, -8, 0, 8, -1])/(12*STEP)
        dx, dy = [ndi.correlate1d(mean, stencil, axis=ax)[region] for ax in (1, 0)]
        gs = (u*dx + v*dy)/d
        gt = (z[0, region] - z[1, region])/(2*e*(u*y - v*x))
        return hst*gs + htt*gt, u*dy - v*dx
    frames = []
    for shift in (e, -e):
        frames.append(scope.take(k + stem_phase_probe(phi, d, shift), rep))
    stack = np.stack(frames, axis=1)
    if blur:
        stack = ndi.gaussian_filter(stack, (0, 0, blur, blur))
    q, obs = features(stack.mean(axis=0))
    mat = q @ q.T
    rhs = q @ obs
    if rep > 1:
        dq, dv = features(stack[:rep // 2].mean(axis=0) - stack[rep // 2:].mean(axis=0))
        frac = (rep // 2)*(rep - rep // 2)/(rep*rep)
        subtract = frac*dq @ dq.T
        correction = frac*dq @ dv
    else:
        subtract = np.zeros_like(mat)
        correction = np.zeros_like(rhs)
    return mat, rhs, subtract, correction


def dual(scope, k, angle, d, e, rep=1, r=1.1, blur=1., n=2):
    """Combine orthogonal phase probes. Limit noise subtraction for weak signals."""
    mats, vecs, subs, errs = zip(*(projective(scope, k, angle + np.pi*i/n, (-1)**i*d, e, rep, r, blur) for i in range(n)))
    k = k.copy()
    k[0] = np.round(k[0], 1)
    mat, sub = sum(mats), sum(subs)
    for f in [.99, .95, .9, .8, .7, .5, 0.]:
        if np.linalg.eigvalsh(.9*mat - f*sub)[0] > 0:
            break
    return k, np.linalg.solve(mat - f*sub, sum(vecs) - f*sum(errs))


def line_system(phi, d, e, frames, radius, smooth, even=1., *, power=False):
    """Remove arbitrary transverse means, retain both parities of each line."""
    a, b = np.cos(phi), np.sin(phi)
    mask = R < radius
    s, t = X[mask], Y[mask]
    col = np.where(mask)[1]
    x, y = a*s - b*t, b*s + a*t
    grid = np.array([y, x])/STEP + 127.5
    im = np.array([ndi.map_coordinates(f, grid, order=3) for f in frames])
    def total(z):
        return np.bincount(col, z, minlength=256)
    count = np.maximum(1, total(np.ones_like(t)))
    base = (im[0] + im[1])/2
    line = total(base)/count
    gs = ndi.correlate1d(line, [1, -8, 0, 8, -1])/(12*STEP*d)
    gt = total(t*(im[0] - im[1]))/(2*e*np.maximum(1.e-12, total(t*t)))
    if smooth:
        gs = ndi.gaussian_filter1d(gs, smooth)
        gt = ndi.gaussian_filter1d(gt, smooth)
    gx = a*gs[col] - b*gt[col]
    gy = b*gs[col] + a*gt[col]
    dx, dy = slopes(x, y)
    data = np.vstack([dx*gx + dy*gy, base])
    # Reverse t within each column. Even and odd components are orthogonal.
    centered = np.array([z - (total(z)/count)[col] for z in data])
    if even != 1.:
        idx = np.zeros(mask.shape, int)
        idx[mask] = np.arange(len(t))
        centered = .5*((1 + even)*centered + (even - 1)*centered[:, idx[::-1][mask]])
    z = centered[:, abs(s) < radius - .06]
    equations = z[:-1] @ z[:-1].T, z[:-1] @ z[-1]
    if power:
        return equations + (z[-1] @ z[-1],)
    return equations


def lines(cam, k, angle, d, e, n, rep, r, smooth, sigma=0.):
    k = k.copy()
    k[0] = np.round(k[0], 1)
    mat = np.zeros((10, 10))
    rhs = np.zeros(10)
    # A pair separated by 45 degrees detects all three allowed quartic modes
    # even in the leading-coefficient test. More views improve noisy estimates.
    for j in range(n):
        phi = angle + j*np.pi/(n if n > 2 else 4)
        carrier = d*(-1)**j
        frames = []
        for shift in [e, -e]:
            p = k + stem_phase_probe(phi, carrier, shift)
            base = cam.take(p, rep).mean(axis=0)
            if sigma:
                # Short inverse filter along focus. The finite-difference
                # gain is empirical. Only odd line residuals are used below.
                h = round(sigma*1.36*10)/10
                op = np.zeros(10)
                op[0] = max(h, .2)
                w = .79*(sigma/op[0])**2
                base = base + w*(2*base - cam.take(p + op, 1)[0] - cam.take(p - op, 1)[0])
            frames.append(base)
        m, v = line_system(phi, carrier, e, frames, r, smooth, .0 if sigma else 1.)
        mat += m
        rhs += v
    return k, np.linalg.solve(mat, rhs)


class OutOfFrames(RuntimeError):
    pass


class Camera:
    def __init__(self, scope, limit):
        self.scope = scope
        self.used = 0
        self.limit = limit
        self.noise = .0

    def read(self):
        while self.used < self.limit:
            self.used += 1
            v = np.array(self.scope.acquire().image, dtype=float)
            if v.shape != (256, 256):
                raise ValueError("Expected a 256 x 256 detector")
            valid = np.isfinite(v)
            v[~valid] = 0.
            gain = v[R < 1.24].mean()
            if gain <= 1.e-7 or valid.mean() < .8:
                continue
            v /= gain
            bad = ~valid | (v > max(5.1, 2. + 5*self.noise)) | (v < - 1.8)
            if self.noise < .23:
                bad |= (v == 0.) & (R < 1.35)
            if np.any(bad):
                fill = ndi.gaussian_filter(np.where(bad, 0., v), .92)
                v[bad] = fill[bad]/np.maximum(1.e-6, ndi.gaussian_filter(1. - bad, .92)[bad])
            # First angular moment of the aperture rim estimates detector motion.
            if .01 < self.noise < .49 and np.any(v[R > 1.52]):
                ring = abs(R - 1.5) < STEP*1.6
                amp = np.clip(v[ring], -.2, 2.)
                shift = (np.array([Y[ring], X[ring]]) @ amp)*STEP/(np.pi*1.5**2)
                if np.linalg.norm(shift) > .105:
                    v = fft.ifft2(ndi.fourier_shift(fft.fft2(v), -shift)).real
            return v/v[R < 1.25].mean()
        raise OutOfFrames('Detector budget exhausted')

    def take(self, p, rep):
        adjust(self.scope, p)
        return np.array([self.read() for _ in range(rep)])


def bound(x):
    p = x.copy()
    p[0] = np.clip(p[0], -140., 140.)
    p[7] = np.clip(p[7], -158., 158.)
    for i, lim in [(1, 320.), (3, 178.), (5, 178.), (8, 65.)]:
        p[i:i + 2] /= max(1., np.linalg.norm(p[i:i + 2])/lim)
    return p


def chromatic_spread(profile):
    """Convert a 200 kV profile to Gaussian RMS focal spread in nm."""
    if profile is None:
        return 0.
    if 'sigma_nm' in profile:
        width = float(profile['sigma_nm'])
    else:
        cc, de, dv, di = [float(profile.get(k, v)) for k, v in
                     [('Cc', 1.2), ('dE', .7), ('dVV', 1.e-6), ('dII', .5e-6)]]
        if not np.isfinite([cc, de, dv, di]).all() or min(cc, de, dv, di) < 0.:
            raise ValueError('Source parameters must be finite and nonnegative')
        energy = 200000.
        rel = (1. + energy/510998.95)/(1. + energy/(2.*510998.95))
        width = cc*1.e6*rel*np.hypot(de/2.355/energy, np.hypot(dv, 2.*di))
    if not np.isfinite(width) or width < 0.:
        raise ValueError('Invalid RMS focal spread')
    return float(width)


def _spatial_gradient(image, half):
    """Centered 2*half order stencil, x and y in units of the target radius."""
    j = np.arange(1, half+1)
    coeff = (-1.)**(j-1) / j * np.cumprod((half+1-j)/(half+j))
    stencil = np.r_[-coeff[::-1], 0., coeff] / STEP
    return [ndi.correlate1d(image, stencil, axis=i) for i in (1, 0)]


def _initial_stig(angle, amplitude=.11):
    setting = np.zeros(10)
    setting[1:3] = amplitude*np.array([np.cos(angle), np.sin(angle)])
    return setting


def _coarse_triplet(frames, angles, amplitude=.11):
    """Estimate ten coefficients from a single A1 triplet.

    Both the modulated response g and the spatial gradient v contain error.
    Profile out a per-pixel correction to g in the local model v = H g,
    H the Hessian of the reduced aberration path. Reweight the largest
    discrepancies instead of taking another complete triplet.
    """
    z = ndi.gaussian_filter(frames, (0., .7, .7))
    roi = (R > .39) & (R < 1.11)
    x, y = X[roi], Y[roi]
    a, b, c = curvature(x, y)
    da, db = np.array([np.cos(angles), np.sin(angles)]) @ z[:, roi] * (2/(3*amplitude))
    gx, gy = (x*da+y*db)/(x*x+y*y), (x*db-y*da)/(x*x+y*y)
    vx, vy = (v[roi] for v in _spatial_gradient(z.mean(axis=0), 12))
    features = np.hstack([a*gx+b*gy, b*gx+c*gy])
    p = np.linalg.solve(features @ features.T, features @ np.r_[vx, vy])
    for _ in range(5):
        xx, xy, yy = p@a, p@b, p@c
        rx, ry = vx-xx*gx-xy*gy, vy-xy*gx-yy*gy
        # Invert 105^2 I + H H^T independently at every detector position.
        aa = 105.**2 + xx*xx + xy*xy
        ab = (xx+yy)*xy
        cc = 105.**2 + yy*yy + xy*xy
        det = aa*cc - ab*ab
        u, v = (cc*rx-ab*ry)/det, (aa*ry-ab*rx)/det
        px, py = gx+xx*u+xy*v, gy+yy*v+xy*u
        loss = rx*u + ry*v
        w = 1./(1.+loss/max(6.*np.median(loss), 1.e-20))
        jx, jy = a*px+b*py, b*px+c*py
        j = np.hstack([(jx*cc-jy*ab)*(w/det), (jy*aa-jx*ab)*(w/det)])
        delta = np.linalg.solve(j @ features.T, j @ np.r_[rx, ry])
        p += delta
        if np.max(abs(delta)) < .001:
            break
    return p


def _transverse_system(phi, d, e, frames):
    """Local gradient equations for one paired directional phase probe.

    With carrier d along s, estimate g_t from opposite transverse offsets.
    Eliminate g_s from I_s using the current trial Hessian, then fit I_t.
    One angle is deliberately underdetermined. Return its information matrix
    and vector, retaining the strong modes for subsequent rotated probes.
    """
    u, v = np.cos(phi), np.sin(phi)
    t = u*Y - v*X
    roi = (R < 1.08) & (abs(t) > .44)
    t = t[roi]
    a, b, c = curvature(X[roi], Y[roi])
    hs = u*u*a + 2*u*v*b + v*v*c
    ht = v*v*a - 2*u*v*b + u*u*c
    hx = (u*u-v*v)*b + u*v*(c-a)
    z = ndi.gaussian_filter(frames, (0., .62, .62))
    dx, dy = (x[roi] for x in _spatial_gradient(z.mean(axis=0), 6))
    ds, dt = u*dx+v*dy, u*dy-v*dx
    gt = (z[0]-z[1])[roi]/(2*e*t)
    p = np.zeros(10)
    for _ in range(3):
        cross = p @ hx
        den = np.sign(d)*np.maximum(np.sign(d)*(d+p@hs), .5*abs(d))
        gs = (ds-cross*gt)/den
        model = hx*gs+ht*gt
        residual = dt-p@model
        jac = model - (hs*gs+hx*gt)*(cross/den)
        mat = (jac*(t*t)) @ jac.T
        rhs = jac @ ((t*t)*(residual+p@jac))
        p = np.linalg.lstsq(mat, rhs, rcond=.001)[0]

    def assess(estimate):
        # Each view is tested against the solution shared by both angles.
        cross = estimate @ hx
        den = np.sign(d)*np.maximum(np.sign(d)*(d+estimate@hs), .5*abs(d))
        gs = (ds-cross*gt)/den
        err = dt-cross*gs-(estimate@ht)*gt
        energy = np.sum((gs*gs+gt*gt)*t*t)
        return np.sqrt(np.sum((t*err)**2)/max(energy, 1.e-20))

    return mat, rhs, assess


def _directional_series(cam, center, update, precision=False):
    """Fuse successive directional pairs in the same lens coordinates.

    The checks are empirical diagnostics on the measured data. No microscope
    score, specimen identifier or known initial misalignment is available.
    """
    gram = np.zeros((10, 10))
    vec = np.zeros(10)
    coarse = center.copy()
    checks = []
    # The first two directions use the transverse derivative of the stripes.
    # The remaining directions compare entire centered stripe profiles.
    for i, (alpha, d) in enumerate([(0., 160.), (54., -160.), (131., 68.), (176., -68.)]):
        if cam.limit - cam.used < 2:
            break
        origin = center.copy()
        origin[0] = np.round(origin[0], 1)
        phi, e = .31 + np.deg2rad(alpha), .4
        pair = np.stack([cam.take(origin + stem_phase_probe(phi, d, h), 1)[0]
                         for h in (e, -e)])
        if i < 2:
            mat, rhs, check = _transverse_system(phi, d, e, pair)
            checks.append((origin, check))
            weight = .42
        else:
            mat, rhs, power = line_system(phi, d, e, pair, .98, 0., power=True)
            weight = .05
        scale = mat.trace()/10.
        if not np.isfinite(scale) or scale < 1.e-14:
            raise ArithmeticError('No usable directional probe response')
        # The local equations measure the unknown plus the actual (rounded)
        # command. Subtract its contribution before accumulating information.
        gram = weight*gram + mat/scale
        vec = weight*vec + (rhs - mat@origin)/scale
        delta = np.linalg.lstsq(gram, vec+gram@center, rcond=.0005)[0]
        stop = False
        if i == 0:
            first_step = np.linalg.norm(delta)
        elif i == 1:
            provisional = bound(center-delta)
            change = coarse-provisional
            fit = [assess(base-provisional) for base, assess in checks]
            checks.clear()
            # Empirical focus relaxation for finite sampling of the two
            # high-curvature views. Keep the same reference in the next fit.
            extra = .075*change[0]
            delta[0] += extra
            vec += extra*gram[:, 0]
            movement = np.linalg.norm(change)
            stop = (cam.noise < .00365 and movement < 3.45 and first_step < 2.8
                    and fit[0] < 2.05 and fit[1] < 2.14 and np.linalg.cond(gram) < 300.)
        center = update((center, delta))
        if i == 2:
            du = center-origin
            rms = np.sqrt(max(0., (power + 2*du@rhs + du@mat@du)/scale))
            stop = (cam.noise < .00485 and movement < 6.7 and first_step < 5.5
                    and rms < .11 and np.linalg.norm(du) < .48 and np.linalg.cond(gram) < 1600.)
        if stop and not precision:
            break
    return center


def _probe_start(cam, sigma):
    """Share the first two frames with the A1 triplet on the clean path.

    Compare the high-frequency differences on the inner disk, where
    changing the small A1 offset has little effect. For a calibrated chromatic
    run, use a repeat at one setting and the focus-diversity path instead.
    """
    angles = .14 + np.arange(3)*2*np.pi/3
    cam.noise = .5
    roi = R < 1.12
    if sigma:
        first, second = cam.take(_initial_stig(0., .2), 2)
    else:
        first, second = [cam.take(_initial_stig(theta), 1)[0] for theta in angles[:2]]
    diff = first-second
    if not sigma:
        hp = diff - ndi.gaussian_filter(diff, .8)
        values = abs(hp[R < .5])
        high = np.sqrt(np.mean(values**2)/2.)
        if high >= .009:
            # A single clipped pixel can dominate an otherwise clean pair.
            # Keep two stripe fits if this robust estimate changes the branch.
            trimmed = np.minimum(values, np.quantile(values, .995))
            high = max(.005, np.sqrt(np.mean(trimmed**2)/2.))
        if high < .009 and np.mean(first[roi] == 0.) < .0002:
            if np.std(first[roi]) < 1.e-5:
                raise ArithmeticError('No usable contrast in the illuminated disk')
            cam.noise = high
            third = cam.take(_initial_stig(angles[2]), 1)[0]
            return _coarse_triplet(np.stack([first, second, third]), angles), None
    dev = abs(diff)[roi]
    cam.noise = np.sqrt(np.mean(np.minimum(dev, np.percentile(dev, 99.3))**2)/2)
    if np.std(first[roi]) < 1.e-5:
        raise ArithmeticError('No usable contrast in the illuminated disk')
    # In the calibrated clean case this is the first frame of capture().
    return None, first if sigma and cam.noise < .005 else None


def correct(scope, sigma=0., budget=150, history=None, *, precision=False):
    """Return the initial error in physical units and set the STEM correction.

    Use zero initial commands and an optional calibrated RMS focal spread (nm).
    An exhausted frame budget keeps the last complete update. Other failures
    restore zero. Set precision=True for a second stripe pair on clean data.
    """
    if not np.isfinite(sigma) or sigma < 0 or not np.isfinite(budget) or budget < 3:
        raise ValueError('Invalid spread or budget')
    cam = Camera(scope, min(int(budget), 150))
    center = np.zeros(10)
    done = False

    def update(result, gain=1.):
        nonlocal center, done
        origin, delta = result
        if not np.isfinite(delta).all():
            raise ArithmeticError('Ill-conditioned correction')
        size = np.linalg.norm(delta)
        scale = 1. if gain is None else min(gain, 190./max(1.e-9, size))
        center = bound(origin - scale*delta)
        done = True
        if history is not None:
            history.append(dict(used=cam.used, noise=cam.noise, correction=center.copy(), size=size))
        return size

    def refine(result):
        update(result)
        return center

    try:
        coarse, first = _probe_start(cam, sigma)
        if coarse is not None:
            # The full coarse update has its own per-knob bounds.
            update((center, 1.01*coarse), gain=None)
            _directional_series(cam, center, refine, precision)
        else:
            noise = cam.noise
            low_dose = noise > .83
            clean = first is not None
            reps = 1 if clean else (2 if noise < .24 else (3 if noise < .49 else 5))
            for i in range(2):
                e = .2 if clean else min(1.95 if low_dose else 1.55, .7 + noise*1.25)
                step = capture(cam, center, i*.9, e, reps, (.91, 1.04)[i], 0. if clean else .55,
                             first if clean and i == 0 else None)
                size = update(step, [1.23, 1.06][i])
            for extra in range(2):
                if (size < 64. and not (low_dose and extra == 0)) or cam.limit - cam.used < 3*reps + 4*reps*2 + 24:
                    break
                size = update(capture(cam, center, 1.85 + extra, e, reps, 1.03, .94 if low_dose else (0. if clean else .55)), 1.06)
            for i in range(2):
                # Widen the transverse perturbation and smoothing kernel in the
                # count-limited regime to recover repeatable spatial gradients.
                if low_dose:
                    size = update(dual(cam, center, .19 + .74*i, 60.*(-1)**i, 2.8,
                                       reps, 1.11, 2.3), .9)
                    continue
                size = update(dual(cam, center, .19 + .74*i, 76.*(-1)**i, .4 if clean else 1.6,
                                 reps, 1.08, .6 if clean else 1.55))
                if clean and size < 4.8:
                    break
            if low_dose and not sigma:
                update(lines(cam, center, .24, 66., 1.8, 3, 3, 1.12, 1.15), .96)
                size = update(lines(cam, center, .57, 72., 1.6, 3, 3, 1.08, 1.1), .92)
                if (precision or size > .54) and cam.limit - cam.used >= 12:
                    update(lines(cam, center, .10, 70., 1.6, 3,
                                 (cam.limit - cam.used) // 6, 1.08, 1.1), .7)
            elif not sigma:
                mid = min(max(1, reps - 1), (cam.limit - cam.used - 16) // 6)
                size = np.inf
                if mid > 0:
                    size = update(lines(cam, center, .24, 66., 1.2, 3, mid, 1.09, .9), .96)
                if precision or size > .65:
                    last = min(reps, (cam.limit - cam.used) // 8)
                    if not precision and size < 3.:
                        last = min(3, last)
                    if last > 0:
                        update(lines(cam, center, .57, 72., 1.2, 4, last, 1.08, 1.), .92)
            else:
                # With a stable, blurred image the two flanking defocus
                # settings are informative. Repeating the central one is not.
                rep = 1 if clean else 2
                mid = min(4, max(0, (cam.limit - cam.used) // (2*(rep+2))))
                size = np.inf
                if mid >= 3:
                    size = update(lines(cam, center, .24, 66., 1.4, mid, rep, 1.06, 1., sigma), .8)
                if precision or size > .58:
                    rep = 1 if clean else 3
                    target = 6 if precision or size > 1.2 else 4
                    last = min(target, (cam.limit - cam.used) // (2*(rep+2)))
                    if last >= 3:
                        update(lines(cam, center, .51, 72., 1.4, last, rep, 1.07, 1., sigma), .78)
    except OutOfFrames:
        if not done:
            adjust(scope, np.zeros(10))
            raise
    except Exception:
        adjust(scope, np.zeros(10))
        raise
    # Choose a small C3 offset to minimize the largest phase error
    # introduced by hardware defocus rounding on the target disk.
    applied = center.copy()
    applied[7] -= (np.sqrt(2) + 1)*(np.round(center[0], 1) - center[0])
    adjust(scope, applied)
    return -center/UNIT


def _stem_align(tem, task, *, chromatic=None, precision=False):
    if task['id'] != 'corrector-ronch' or task['target']['aperture_mrad'] != 45.:
        raise ValueError('For the 45 mrad Ronchigram task only')
    profile = task.get('chromatic') if chromatic is None else chromatic
    sigma = chromatic_spread(profile)
    correct(tem, sigma, task['budget'], precision=precision)


def align(tem, task, *, chromatic=None, precision=False):
    """Run the public 3.8 policy. Optional precision requests extra STEM fits."""
    if task['id'] == 'tem-focus-stig':
        correct_tem(tem, task, chromatic=chromatic)
    elif task['id'] == 'corrector-ronch':
        _stem_align(tem, task, chromatic=chromatic, precision=precision)
    else:
        raise ValueError("Unsupported TEM-view task")
