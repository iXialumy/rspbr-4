use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use rspbr_core::accel::GeometricPrimitive;
use rspbr_core::camera::PerspectiveCamera;
use rspbr_core::geometry::{Bounds2, Transform, Vec2, Vector3};
use rspbr_core::light::PointLight;
use rspbr_core::material::DiffuseMaterial;
use rspbr_core::shapes::Sphere;
use rspbr_core::spectrum::ConstantSpectrum;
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

fn diffuse_sphere(radius: f32, center: Vector3, reflectance: f32) -> Box<GeometricPrimitive> {
    Box::new(GeometricPrimitive::new(
        Box::new(Sphere::new(radius, Transform::translate(center))),
        Box::new(DiffuseMaterial::new(Box::new(ConstantSpectrum::new(reflectance)))),
    ))
}

fn point_light(position: Vector3, intensity: f32) -> Box<PointLight> {
    Box::new(PointLight::new(
        Transform::translate(position),
        Box::new(ConstantSpectrum::new(intensity)),
        1.0,
    ))
}

/// No scene-file format exists yet (that's v1's job), so this is hardcoded:
/// a giant sphere as a ground plane (the classic trick for a "floor" when
/// `Sphere` is the only `Shape` implemented yet), three spheres of varying
/// brightness close enough together to bounce light off each other, and
/// three point lights from different directions. Every material/light is a
/// `ConstantSpectrum`, so this renders in grayscale — see the note where
/// this function is called about why color isn't possible yet.
///
/// Two things worth looking for in the render: soft double/triple shadows
/// where the three lights' shadows don't overlap, and indirect bounce light
/// visibly brightening the crevice between the two large spheres (and the
/// floor beneath them) beyond what direct light alone reaches.
fn hardcoded_scene(width: u32, height: u32) -> Scene {
    let mut scene = Scene::new();

    // Floor: radius 1000 puts its surface at y = -1 near the origin, close
    // enough to flat to read as a ground plane in view.
    scene.add_primitive(diffuse_sphere(1000.0, Vector3::new(0.0, -1001.0, 0.0), 0.5));

    // Bright sphere: reflects plenty of light onto its darker neighbor.
    scene.add_primitive(diffuse_sphere(1.0, Vector3::new(-1.6, 0.0, 0.0), 0.85));
    // Dark sphere, tucked close behind/beside the bright one — the crevice
    // between them is where indirect bounce light shows up most clearly.
    scene.add_primitive(diffuse_sphere(1.0, Vector3::new(1.2, 0.0, -0.7), 0.2));
    // Small sphere out front, closer to the camera, for depth variety.
    scene.add_primitive(diffuse_sphere(0.5, Vector3::new(0.0, -0.5, 1.6), 0.6));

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
