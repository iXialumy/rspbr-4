use clap::Parser;
use rspbr_core::{Film, RenderSettings, Renderer, Scene};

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

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let renderer = pollster::block_on(Renderer::new())?;

    // Scene loading from a file format is not implemented yet — v1 will grow a
    // simple scene description format here. Placeholder empty scene for now.
    let scene = Scene::new();

    let settings = RenderSettings {
        width: args.width,
        height: args.height,
        samples_per_pixel: args.spp,
        ..Default::default()
    };

    let film = renderer.render(&scene, settings)?;

    let buffer: Vec<u8> = film
        .get_image()
        .iter()
        .map(|&c| (c.clamp(0.0, 1.0) * 255.0) as u8)
        .collect();
    image::save_buffer(
        &args.output,
        &buffer,
        film.width(),
        film.height(),
        image::ColorType::Rgba8,
    )?;

    println!("wrote {}", args.output);
    Ok(())
}
