use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use rspbr_core::accel::{GeometricPrimitive, Primitive};
use rspbr_core::camera::PerspectiveCamera;
use rspbr_core::geometry::{Bounds2, Transform, Vec2, Vector3};
use rspbr_core::light::{Light, PointLight};
use rspbr_core::material::{ConductorMaterial, DielectricMaterial, DiffuseMaterial, Material};
use rspbr_core::shapes::{Shape, Sphere};
use rspbr_core::spectrum::{ConstantSpectrum, PiecewiseLinearSpectrum, Spectrum};
use rspbr_core::{Film, RenderSettings, Renderer, RgbFilm, Scene};

/// rspbr: GPU wavefront path tracer CLI.
#[derive(Parser)]
struct Args {
    /// Output image path.
    #[arg(short, long, default_value = "out.png")]
    output: String,

    #[arg(long, default_value_t = 640)]
    width: u32,

    #[arg(long, default_value_t = 480)]
    height: u32,

    #[arg(long, default_value_t = 16)]
    spp: u32,

    /// Use the GPU wavefront path instead of the CPU path tracer. Off by
    /// default — not yet visually verified at real resolutions.
    #[arg(long, default_value_t = false)]
    gpu: bool,

    /// Load a pbrt (.pbrt) scene file instead of the hardcoded demo scene.
    /// Only a subset of pbrt's format is supported — see
    /// rspbr_core::pbrt_parser's module doc comment. `--width`/`--height`
    /// are ignored in this mode; resolution comes from the file's `Film`
    /// directive (or its default) instead.
    #[arg(long)]
    scene: Option<std::path::PathBuf>,
}

fn diffuse_sphere(radius: f32, center: Vector3, reflectance: Spectrum) -> Primitive {
    Primitive::Geometric(GeometricPrimitive::new(
        Shape::Sphere(Sphere::new(radius, Transform::translate(center))),
        Material::Diffuse(DiffuseMaterial::new(reflectance)),
    ))
}

fn metal_sphere(radius: f32, center: Vector3, eta: Spectrum, k: Spectrum) -> Primitive {
    Primitive::Geometric(GeometricPrimitive::new(
        Shape::Sphere(Sphere::new(radius, Transform::translate(center))),
        Material::Conductor(ConductorMaterial::new(eta, k)),
    ))
}

fn glass_sphere(radius: f32, center: Vector3, eta: f32) -> Primitive {
    Primitive::Geometric(GeometricPrimitive::new(
        Shape::Sphere(Sphere::new(radius, Transform::translate(center))),
        Material::Dielectric(DielectricMaterial::new(eta)),
    ))
}

fn point_light(position: Vector3, intensity: f32) -> Light {
    Light::Point(PointLight::new(
        Transform::translate(position),
        Spectrum::Constant(ConstantSpectrum::new(intensity)),
        1.0,
    ))
}

/// Hand-picked reflectance curves, not measured data — just enough
/// wavelength variation to produce distinguishable colors.
fn reddish() -> Spectrum {
    Spectrum::PiecewiseLinear(PiecewiseLinearSpectrum::new(
        vec![360.0, 500.0, 580.0, 620.0, 830.0],
        vec![0.05, 0.05, 0.3, 0.75, 0.8],
    ))
}

fn greenish() -> Spectrum {
    Spectrum::PiecewiseLinear(PiecewiseLinearSpectrum::new(
        vec![360.0, 460.0, 530.0, 560.0, 620.0, 830.0],
        vec![0.03, 0.05, 0.75, 0.8, 0.15, 0.03],
    ))
}

/// Hand-picked approximation of copper's complex IOR: `eta` dips and `k`
/// rises toward long wavelengths, which is what gives copper its reddish
/// reflectance (see `bxdf::fr_complex1`) — not measured data, same as the
/// reflectance curves above.
fn copper_eta() -> Spectrum {
    Spectrum::PiecewiseLinear(PiecewiseLinearSpectrum::new(
        vec![360.0, 450.0, 500.0, 550.0, 600.0, 650.0, 830.0],
        vec![1.3, 1.15, 1.0, 0.6, 0.3, 0.24, 0.24],
    ))
}

fn copper_k() -> Spectrum {
    Spectrum::PiecewiseLinear(PiecewiseLinearSpectrum::new(
        vec![360.0, 450.0, 500.0, 550.0, 600.0, 650.0, 830.0],
        vec![1.9, 2.1, 2.5, 2.9, 3.3, 3.6, 3.6],
    ))
}

/// Silver's real IOR is nearly flat across the visible range (unlike
/// copper's), which is what makes it a neutral, not tinted, mirror.
fn silver_eta() -> Spectrum {
    Spectrum::Constant(ConstantSpectrum::new(0.15))
}

fn silver_k() -> Spectrum {
    Spectrum::Constant(ConstantSpectrum::new(3.5))
}

/// Glass spheres scattered *between the camera and the rest of the scene*
/// (z closer to the camera's -8 than the diffuse/metal cluster's z~0..1.6),
/// not behind it — that's what puts something worth refracting (the colored
/// diffuse spheres, the mirrors, the ground) directly behind each glass
/// sphere from the camera's view, instead of empty background. `(radius, x,
/// z)`; `y` is always `radius - 1.0` so each sphere rests on the ground
/// plane (its surface is at `y = -1`, see `hardcoded_scene`).
const FRONT_GLASS: [(f32, f32, f32); 12] = [
    (0.35, -2.5, -3.0),
    (0.30, -1.5, -4.5),
    (0.45, -0.5, -2.5),
    (0.25, 0.3, -5.0),
    (0.40, 1.0, -3.5),
    (0.30, 1.8, -4.8),
    (0.50, 2.3, -2.0),
    (0.20, -3.0, -4.0),
    (0.35, 2.8, -3.3),
    (0.28, -0.8, -5.5),
    (0.32, 0.0, -1.8),
    (0.22, 1.3, -5.8),
];

/// Hardcoded test scene (no scene-file format yet): a ground-plane sphere,
/// two diffuse spheres close enough to bounce light off each other, copper
/// and silver mirror spheres, a handful of glass spheres among that cluster,
/// a dozen more glass spheres in front of all of it (`FRONT_GLASS`) so their
/// refraction is the first thing the camera sees, and three point lights.
fn hardcoded_scene(width: u32, height: u32) -> Scene {
    let mut scene = Scene::new();

    // radius 1000 => nearly flat, reads as a ground plane
    scene.add_primitive(diffuse_sphere(
        1000.0,
        Vector3::new(0.0, -1001.0, 0.0),
        Spectrum::Constant(ConstantSpectrum::new(0.5)),
    ));

    scene.add_primitive(diffuse_sphere(1.0, Vector3::new(-1.6, 0.0, 0.0), reddish()));
    scene.add_primitive(diffuse_sphere(1.0, Vector3::new(1.2, 0.0, -0.7), greenish()));
    scene.add_primitive(metal_sphere(0.5, Vector3::new(0.0, -0.5, 1.6), copper_eta(), copper_k()));
    scene.add_primitive(metal_sphere(0.4, Vector3::new(-2.6, -0.6, 1.2), silver_eta(), silver_k()));

    // A few glass spheres among the diffuse/metal cluster itself...
    scene.add_primitive(glass_sphere(0.45, Vector3::new(-1.0, -0.55, 2.1), 1.5));
    scene.add_primitive(glass_sphere(0.4, Vector3::new(1.6, -0.6, 2.5), 1.5));
    scene.add_primitive(glass_sphere(0.25, Vector3::new(0.4, -0.75, 3.3), 1.5));
    scene.add_primitive(glass_sphere(0.35, Vector3::new(-0.3, 0.5, 1.0), 1.5));

    // ...and many more out in front of it, refracting all of the above.
    for &(radius, x, z) in &FRONT_GLASS {
        scene.add_primitive(glass_sphere(radius, Vector3::new(x, radius - 1.0, z), 1.5));
    }

    scene.add_light(point_light(Vector3::new(4.0, 5.0, -3.0), 120.0)); // key
    scene.add_light(point_light(Vector3::new(-5.0, 3.0, 2.0), 30.0)); // fill
    scene.add_light(point_light(Vector3::new(0.0, 2.0, -6.0), 25.0)); // rim, behind the spheres

    let aspect = width as f32 / height as f32;
    let screen_window = Bounds2 {
        min: Vec2::new(-aspect, -1.0),
        max: Vec2::new(aspect, 1.0),
    };
    let film: Box<dyn Film> = Box::new(RgbFilm::new(width, height));
    // camera space looks down +z; pulled back to z=-8 to fit the wider layout
    let camera = PerspectiveCamera::new(
        Transform::translate(Vector3::new(0.0, 0.0, -8.0)),
        film,
        60.0,
        screen_window,
    );
    scene.set_camera(camera);

    scene
}

fn main() -> anyhow::Result<()> {
    use rspbr_core::camera::Camera;

    let args = Args::parse();

    let renderer = pollster::block_on(Renderer::new())?;

    let (scene, width, height) = match &args.scene {
        Some(path) => {
            let scene = rspbr_core::pbrt_parser::parse_scene_file(path)
                .map_err(|e| anyhow::anyhow!("failed to parse scene file {}: {e}", path.display()))?;
            let resolution = scene
                .camera
                .as_ref()
                .expect("pbrt_parser always sets a camera, defaulting one in if the file didn't")
                .get_film()
                .full_resolution();
            (scene, resolution.x, resolution.y)
        }
        None => (hardcoded_scene(args.width, args.height), args.width, args.height),
    };

    let settings = RenderSettings {
        width,
        height,
        samples_per_pixel: args.spp,
        ..Default::default()
    };

    // GPU progress is per-wave (one sample for every pixel at once), not per-pixel
    let film = if args.gpu {
        let progress = ProgressBar::new(args.spp as u64);
        progress.set_style(
            ProgressStyle::with_template("{bar:40.cyan/blue} {pos}/{len} samples ({eta} left)")
                .unwrap()
                .progress_chars("=>-"),
        );
        let film = renderer.render_gpu(&scene, settings, || progress.inc(1))?;
        progress.finish_with_message("render complete");
        film
    } else {
        let progress = ProgressBar::new((width * height) as u64);
        progress.set_style(
            ProgressStyle::with_template("{bar:40.cyan/blue} {pos}/{len} pixels ({eta} left)")
                .unwrap()
                .progress_chars("=>-"),
        );
        let film = renderer.render(&scene, settings, || progress.inc(1))?;
        progress.finish_with_message("render complete");
        film
    };

    let buffer: Vec<u8> = film
        .get_image()
        .iter()
        .map(|&c| (c.clamp(0.0, 1.0) * 255.0) as u8)
        .collect();
    image::save_buffer(
        &args.output,
        &buffer,
        film.width,
        film.height,
        image::ColorType::Rgba8,
    )?;

    println!("wrote {}", args.output);
    Ok(())
}
