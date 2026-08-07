use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use rspbr_core::accel::GeometricPrimitive;
use rspbr_core::camera::PerspectiveCamera;
use rspbr_core::geometry::{Bounds2, Transform, Vec2, Vector3};
use rspbr_core::light::PointLight;
use rspbr_core::material::DiffuseMaterial;
use rspbr_core::shapes::Sphere;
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
}

fn diffuse_sphere(radius: f32, center: Vector3, reflectance: Box<dyn Spectrum>) -> Box<GeometricPrimitive> {
    Box::new(GeometricPrimitive::new(
        Box::new(Sphere::new(radius, Transform::translate(center))),
        Box::new(DiffuseMaterial::new(reflectance)),
    ))
}

fn point_light(position: Vector3, intensity: f32) -> Box<PointLight> {
    Box::new(PointLight::new(
        Transform::translate(position),
        Box::new(ConstantSpectrum::new(intensity)),
        1.0,
    ))
}

/// Hand-picked, illustrative reflectance curves — not measured data or a
/// Jakob–Hanika RGB-to-spectrum solve, just enough wavelength dependence for
/// `PixelSensor::to_sensor_rgb` to actually pull distinguishable colors out
/// (see its doc comment). Each is a saturated-but-not-cartoonish bump/ramp
/// over the [360, 830]nm visible range.
fn reddish() -> Box<dyn Spectrum> {
    Box::new(PiecewiseLinearSpectrum::new(
        vec![360.0, 500.0, 580.0, 620.0, 830.0],
        vec![0.05, 0.05, 0.3, 0.75, 0.8],
    ))
}

fn greenish() -> Box<dyn Spectrum> {
    Box::new(PiecewiseLinearSpectrum::new(
        vec![360.0, 460.0, 530.0, 560.0, 620.0, 830.0],
        vec![0.03, 0.05, 0.75, 0.8, 0.15, 0.03],
    ))
}

fn blueish() -> Box<dyn Spectrum> {
    Box::new(PiecewiseLinearSpectrum::new(
        vec![360.0, 420.0, 480.0, 540.0, 830.0],
        vec![0.75, 0.8, 0.35, 0.05, 0.02],
    ))
}

/// No scene-file format exists yet (that's v1's job), so this is hardcoded:
/// a giant sphere as a ground plane (the classic trick for a "floor" when
/// `Sphere` is the only `Shape` implemented yet), three colored spheres close
/// enough together to bounce light off each other, and three point lights
/// from different directions.
///
/// Things worth looking for in the render: soft double/triple shadows where
/// the three lights' shadows don't overlap; indirect bounce light visibly
/// brightening the crevice between the red and green spheres (and the floor
/// beneath them) beyond what direct light alone reaches; and a faint color
/// tint bleeding from the bright red sphere onto its dark green neighbor —
/// diffuse interreflection, not just brightness.
fn hardcoded_scene(width: u32, height: u32) -> Scene {
    let mut scene = Scene::new();

    // Floor: radius 1000 puts its surface at y = -1 near the origin, close
    // enough to flat to read as a ground plane in view.
    scene.add_primitive(diffuse_sphere(
        1000.0,
        Vector3::new(0.0, -1001.0, 0.0),
        Box::new(ConstantSpectrum::new(0.5)),
    ));

    // Bright red sphere: reflects plenty of (reddish) light onto its dark neighbor.
    scene.add_primitive(diffuse_sphere(1.0, Vector3::new(-1.6, 0.0, 0.0), reddish()));
    // Dark green sphere, tucked close behind/beside the red one — the
    // crevice between them is where indirect bounce light (and color
    // bleed) shows up most clearly.
    scene.add_primitive(diffuse_sphere(1.0, Vector3::new(1.2, 0.0, -0.7), greenish()));
    // Small blue sphere out front, closer to the camera, for depth variety.
    scene.add_primitive(diffuse_sphere(0.5, Vector3::new(0.0, -0.5, 1.6), blueish()));

    scene.add_light(point_light(Vector3::new(4.0, 5.0, -3.0), 120.0)); // key
    scene.add_light(point_light(Vector3::new(-5.0, 3.0, 2.0), 30.0)); // fill
    scene.add_light(point_light(Vector3::new(0.0, 2.0, -6.0), 25.0)); // rim, behind the spheres

    let aspect = width as f32 / height as f32;
    let screen_window = Bounds2 {
        min: Vec2::new(-aspect, -1.0),
        max: Vec2::new(aspect, 1.0),
    };
    let film: Box<dyn Film> = Box::new(RgbFilm::new(width, height));
    // pbrt's camera space looks down +z (not -z) — see `Transform::perspective`'s
    // near/far mapping in geometry.rs. Pulled back further than the single-sphere
    // scene (z = -8, not -5) to fit the wider layout in frame.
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
    let args = Args::parse();

    let renderer = pollster::block_on(Renderer::new())?;
    let scene = hardcoded_scene(args.width, args.height);

    let settings = RenderSettings {
        width: args.width,
        height: args.height,
        samples_per_pixel: args.spp,
        ..Default::default()
    };

    let progress = ProgressBar::new((args.width * args.height) as u64);
    progress.set_style(
        ProgressStyle::with_template("{bar:40.cyan/blue} {pos}/{len} pixels ({eta} left)")
            .unwrap()
            .progress_chars("=>-"),
    );

    let film = renderer.render(&scene, settings, || progress.inc(1))?;
    progress.finish_with_message("render complete");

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
