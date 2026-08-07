//! Ch 4 — spectra/color, ported for the GPU wavefront path. Two halves:
//! `GpuSpectrum`/`spectrum_eval`/`spectrum_sample4` (port of `spectrum::Spectrum`,
//! `Constant`/`PiecewiseLinear`) for scene spectra, and `pixel_sensor_to_rgb`
//! (fixed CIE X/Y/Z curves + sRGB matrix, port of `film::PixelSensor`) for
//! turning a spectral sample into film RGB.

const LAMBDA_MIN: f32 = 360.0;
const LAMBDA_MAX: f32 = 830.0;

const SPECTRUM_TAG_CONSTANT: u32 = 0u;
const SPECTRUM_TAG_PIECEWISE_LINEAR: u32 = 1u;

/// Mirrors `gpu_accel::GpuSpectrum`.
struct GpuSpectrum {
    tag: u32,
    offset: u32,
    count: u32,
    constant_value: f32,
}

// Shared pool backing every `GpuSpectrum` a scene references.
@group(0) @binding(19) var<storage, read> spectrum_samples: array<vec2<f32>>;

/// Mirrors `Spectrum::eval`. Linear scan, not binary search — spectra here
/// have only a handful of samples.
fn spectrum_eval(spec: GpuSpectrum, lambda: f32) -> f32 {
    if (spec.tag == SPECTRUM_TAG_CONSTANT) {
        return spec.constant_value;
    }
    if (spec.count < 2u) {
        return 0.0;
    }
    let first = spectrum_samples[spec.offset].x;
    let last = spectrum_samples[spec.offset + spec.count - 1u].x;
    if (lambda < first || lambda > last) {
        return 0.0;
    }

    // Rightmost sample index with lambdas[o] <= lambda, clamped for o+1.
    var o: u32 = 0u;
    for (var i: u32 = 0u; i < spec.count - 1u; i = i + 1u) {
        if (spectrum_samples[spec.offset + i + 1u].x <= lambda) {
            o = i + 1u;
        }
    }
    o = min(o, spec.count - 2u);

    let lo = spectrum_samples[spec.offset + o];
    let hi = spectrum_samples[spec.offset + o + 1u];
    if (hi.x == lo.x) {
        return lo.y;
    }
    let t = (lambda - lo.x) / (hi.x - lo.x);
    return lo.y + t * (hi.y - lo.y);
}

/// Evaluate at all 4 hero wavelengths.
fn spectrum_sample4(spec: GpuSpectrum, lambda: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        spectrum_eval(spec, lambda.x),
        spectrum_eval(spec, lambda.y),
        spectrum_eval(spec, lambda.z),
        spectrum_eval(spec, lambda.w),
    );
}

/// Mirrors `spectrum::SampledWavelengths`.
struct SampledWavelengths {
    lambda: vec4<f32>,
    pdf: vec4<f32>,
}

/// §4.5.1 — stratifies one uniform sample into 4 equally-spaced wavelengths,
/// wrapping around if an offset overflows the range.
fn sample_wavelengths_uniform(u: f32, lambda_min: f32, lambda_max: f32) -> SampledWavelengths {
    var swl: SampledWavelengths;
    swl.lambda.x = lambda_min + u * (lambda_max - lambda_min);

    let delta = (lambda_max - lambda_min) / 4.0;
    var prev = swl.lambda.x;
    for (var i: u32 = 1u; i < 4u; i = i + 1u) {
        var next = prev + delta;
        if (next > lambda_max) {
            next = lambda_min + (next - lambda_max);
        }
        swl.lambda[i] = next;
        prev = next;
    }

    let pdf = 1.0 / (lambda_max - lambda_min);
    swl.pdf = vec4<f32>(pdf, pdf, pdf, pdf);
    return swl;
}

/// Component-wise division; returns 0 instead of NaN/Inf where divisor is 0.
fn safe_div4(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        select(0.0, a.x / b.x, b.x != 0.0),
        select(0.0, a.y / b.y, b.y != 0.0),
        select(0.0, a.z / b.z, b.z != 0.0),
        select(0.0, a.w / b.w, b.w != 0.0),
    );
}

/// Mean of the 4 hero-wavelength components.
fn average4(v: vec4<f32>) -> f32 {
    return (v.x + v.y + v.z + v.w) * 0.25;
}

// --- film.rs's PixelSensor, ported ---

/// ∫ Ȳ(λ) dλ over the visible range.
const CIE_Y_INTEGRAL: f32 = 106.856895;

const IMAGING_RATIO: f32 = 1.0;

/// `lambdas`/`values` are padded to 18 entries (longest of the three curves)
/// by repeating the final sample; `count` is the real sample count so the
/// scan never reads the padding.
fn piecewise_eval18(lambdas: array<f32, 18>, values: array<f32, 18>, count: u32, lambda: f32) -> f32 {
    if (lambda < lambdas[0] || lambda > lambdas[count - 1u]) {
        return 0.0;
    }
    var o: u32 = 0u;
    for (var i: u32 = 0u; i < count - 1u; i = i + 1u) {
        if (lambdas[i + 1u] <= lambda) {
            o = i + 1u;
        }
    }
    o = min(o, count - 2u);
    let lo_l = lambdas[o];
    let lo_v = values[o];
    let hi_l = lambdas[o + 1u];
    let hi_v = values[o + 1u];
    if (hi_l == lo_l) {
        return lo_v;
    }
    let t = (lambda - lo_l) / (hi_l - lo_l);
    return lo_v + t * (hi_v - lo_v);
}

// Approximation of the CIE 1931 2° standard observer X̄(λ) color-matching function.
const CIE_X_LAMBDAS: array<f32, 18> = array<f32, 18>(
    380.0, 420.0, 440.0, 460.0, 480.0, 500.0, 520.0, 540.0, 560.0, 580.0,
    600.0, 620.0, 640.0, 660.0, 680.0, 700.0, 720.0, 780.0,
);
const CIE_X_VALUES: array<f32, 18> = array<f32, 18>(
    0.0014, 0.1344, 0.3483, 0.2908, 0.0956, 0.0049, 0.0633, 0.2904, 0.5945, 0.9163,
    1.0622, 0.8544, 0.4479, 0.1649, 0.0468, 0.0114, 0.0029, 0.0,
);

// Ȳ(λ) — 12 real sample pairs, padded to 18 by repeating the last.
const CIE_Y_LAMBDAS: array<f32, 18> = array<f32, 18>(
    380.0, 420.0, 460.0, 500.0, 540.0, 555.0, 580.0, 600.0, 620.0, 660.0,
    700.0, 780.0, 780.0, 780.0, 780.0, 780.0, 780.0, 780.0,
);
const CIE_Y_VALUES: array<f32, 18> = array<f32, 18>(
    0.0, 0.004, 0.06, 0.323, 0.954, 1.0, 0.87, 0.631, 0.381, 0.061,
    0.0041, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
);

// Z̄(λ) — 13 real sample pairs, padded to 18 the same way.
const CIE_Z_LAMBDAS: array<f32, 18> = array<f32, 18>(
    380.0, 400.0, 420.0, 440.0, 460.0, 480.0, 500.0, 520.0, 540.0, 560.0,
    580.0, 600.0, 780.0, 780.0, 780.0, 780.0, 780.0, 780.0,
);
const CIE_Z_VALUES: array<f32, 18> = array<f32, 18>(
    0.0065, 0.2074, 0.9291, 1.7826, 1.6692, 1.0539, 0.323, 0.0703, 0.0078, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
);

fn cie_x_bar_eval(lambda: f32) -> f32 {
    return piecewise_eval18(CIE_X_LAMBDAS, CIE_X_VALUES, 18u, lambda);
}
fn cie_y_bar_eval(lambda: f32) -> f32 {
    return piecewise_eval18(CIE_Y_LAMBDAS, CIE_Y_VALUES, 12u, lambda);
}
fn cie_z_bar_eval(lambda: f32) -> f32 {
    return piecewise_eval18(CIE_Z_LAMBDAS, CIE_Z_VALUES, 13u, lambda);
}

/// Standard CIE XYZ (D65) -> linear sRGB matrix.
fn xyz_to_linear_srgb(xyz: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        3.2406 * xyz.x - 1.5372 * xyz.y - 0.4986 * xyz.z,
        -0.9689 * xyz.x + 1.8758 * xyz.y + 0.0415 * xyz.z,
        0.0557 * xyz.x - 0.2040 * xyz.y + 1.0570 * xyz.z,
    );
}

/// Mirrors `PixelSensor::to_sensor_rgb`, specialized to the CIE X/Y/Z curves.
fn pixel_sensor_to_rgb(l: vec4<f32>, lambda: vec4<f32>, pdf: vec4<f32>) -> vec3<f32> {
    let l_over_pdf = safe_div4(l, pdf);
    let x_bar = vec4<f32>(
        cie_x_bar_eval(lambda.x), cie_x_bar_eval(lambda.y), cie_x_bar_eval(lambda.z), cie_x_bar_eval(lambda.w),
    );
    let y_bar = vec4<f32>(
        cie_y_bar_eval(lambda.x), cie_y_bar_eval(lambda.y), cie_y_bar_eval(lambda.z), cie_y_bar_eval(lambda.w),
    );
    let z_bar = vec4<f32>(
        cie_z_bar_eval(lambda.x), cie_z_bar_eval(lambda.y), cie_z_bar_eval(lambda.z), cie_z_bar_eval(lambda.w),
    );
    let xyz = vec3<f32>(
        average4(x_bar * l_over_pdf),
        average4(y_bar * l_over_pdf),
        average4(z_bar * l_over_pdf),
    ) / CIE_Y_INTEGRAL;
    return xyz_to_linear_srgb(xyz) * IMAGING_RATIO;
}
