//! Appendix C — Processing the Scene Description: a parser for (a subset of)
//! pbrt's own `.pbrt` scene-file format, producing a `Scene` this crate can
//! render directly.
//!
//! v0 scope, in the spirit of every other narrowing in this crate: the file
//! *grammar* (tokens, quoted `"type name"` parameters, bracketed arrays, the
//! graphics-state/transform stack) is the real pbrt one, but only directives
//! and types this renderer actually has something to build get handled.
//! `Sampler`/`Integrator`/`Accelerator`/`PixelFilter`/`ColorSpace` are parsed
//! and discarded — this renderer's sampler/integrator/accelerator are fixed,
//! so there's nothing for those directives to configure, but skipping them
//! outright (rather than erroring) lets ordinary pbrt scene files load
//! without hand-editing. Anything that would silently change *what's in the
//! image* if ignored — an unsupported `Shape`/`Material`/`Camera`/`LightSource`
//! type, `AreaLightSource`, `Texture`, named materials, object instancing,
//! `Include`/`Import` — is a hard parse error instead: a wrong-looking render
//! is worse than a clear "not supported yet".
//!
//! Not supported at all yet (would need real new subsystems, not just parser
//! coverage): area/infinite lights, textures, any shape but `sphere`,
//! object instancing, media/volumes, file inclusion. RGB-valued spectral
//! parameters (`"rgb reflectance"`, `"rgb I"`, `"rgb eta"`/`"rgb k"`) go
//! through [`rgb_to_illustrative_spectrum`] — a hand-authored ramp, not real
//! Jakob–Hanika RGB-to-spectrum upsampling (`spectrum.rs`'s `Spectrum` doc
//! comment already defers that as a separate, data-dependent subsystem).

use crate::accel::{GeometricPrimitive, Primitive};
use crate::camera::PerspectiveCamera;
use crate::film::RgbFilm;
use crate::geometry::{Bounds2, Point3, Transform, Vec2, Vector3};
use crate::light::{Light, PointLight};
use crate::material::{ConductorMaterial, DielectricMaterial, DiffuseMaterial, Material};
use crate::scene::Scene;
use crate::shapes::{Shape, Sphere};
use crate::spectrum::{ConstantSpectrum, PiecewiseLinearSpectrum, Spectrum};
use std::fmt;

#[derive(Debug)]
pub enum PbrtParseError {
    Io(std::io::Error),
    Syntax { line: usize, message: String },
    Unsupported { line: usize, message: String },
}

impl fmt::Display for PbrtParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PbrtParseError::Io(e) => write!(f, "I/O error reading scene file: {e}"),
            PbrtParseError::Syntax { line, message } => write!(f, "line {line}: {message}"),
            PbrtParseError::Unsupported { line, message } => write!(f, "line {line}: {message}"),
        }
    }
}

impl std::error::Error for PbrtParseError {}

impl From<std::io::Error> for PbrtParseError {
    fn from(e: std::io::Error) -> Self {
        PbrtParseError::Io(e)
    }
}

pub fn parse_scene_file(path: &std::path::Path) -> Result<Scene, PbrtParseError> {
    let source = std::fs::read_to_string(path)?;
    parse_scene(&source)
}

pub fn parse_scene(source: &str) -> Result<Scene, PbrtParseError> {
    let tokens = tokenize(source)?;
    Parser::new(&tokens).parse()
}

// --- Tokenizer ---

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Ident(String),
    Str(String),
    Num(f64),
    LBracket,
    RBracket,
}

fn tokenize(src: &str) -> Result<Vec<(Token, usize)>, PbrtParseError> {
    let mut tokens = Vec::new();
    let mut chars = src.char_indices().peekable();
    let mut line = 1usize;

    while let Some(&(i, c)) = chars.peek() {
        match c {
            '\n' => {
                line += 1;
                chars.next();
            }
            c if c.is_whitespace() => {
                chars.next();
            }
            '#' => {
                for (_, c) in chars.by_ref() {
                    if c == '\n' {
                        line += 1;
                        break;
                    }
                }
            }
            '[' => {
                chars.next();
                tokens.push((Token::LBracket, line));
            }
            ']' => {
                chars.next();
                tokens.push((Token::RBracket, line));
            }
            '"' => {
                chars.next();
                let start = i + 1;
                let mut end = start;
                let mut closed = false;
                for (j, c) in chars.by_ref() {
                    if c == '"' {
                        end = j;
                        closed = true;
                        break;
                    }
                    if c == '\n' {
                        line += 1;
                    }
                }
                if !closed {
                    return Err(PbrtParseError::Syntax { line, message: "unterminated string".into() });
                }
                tokens.push((Token::Str(src[start..end].to_string()), line));
            }
            '-' | '+' | '.' | '0'..='9' => {
                let start = i;
                let mut end = i;
                chars.next();
                while let Some(&(j, c)) = chars.peek() {
                    if c.is_ascii_digit() || c == '.' || c == 'e' || c == 'E' || c == '-' || c == '+' {
                        end = j;
                        chars.next();
                    } else {
                        break;
                    }
                }
                let text = &src[start..=end];
                let value: f64 = text
                    .parse()
                    .map_err(|_| PbrtParseError::Syntax { line, message: format!("invalid number '{text}'") })?;
                tokens.push((Token::Num(value), line));
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = i;
                let mut end = i;
                chars.next();
                while let Some(&(j, c)) = chars.peek() {
                    if c.is_alphanumeric() || c == '_' {
                        end = j;
                        chars.next();
                    } else {
                        break;
                    }
                }
                tokens.push((Token::Ident(src[start..=end].to_string()), line));
            }
            other => {
                return Err(PbrtParseError::Syntax { line, message: format!("unexpected character '{other}'") });
            }
        }
    }
    Ok(tokens)
}

// --- Parameter lists: `"type name" value` or `"type name" [values...]` ---

enum ParamValue {
    Nums(Vec<f64>),
    Strs(Vec<String>),
}

struct Param {
    name: String,
    value: ParamValue,
}

struct ParamList(Vec<Param>);

impl ParamList {
    fn nums(&self, name: &str) -> Option<&[f64]> {
        self.0.iter().find(|p| p.name == name).and_then(|p| match &p.value {
            ParamValue::Nums(v) => Some(v.as_slice()),
            ParamValue::Strs(_) => None,
        })
    }

    fn strs(&self, name: &str) -> Option<&[String]> {
        self.0.iter().find(|p| p.name == name).and_then(|p| match &p.value {
            ParamValue::Strs(v) => Some(v.as_slice()),
            ParamValue::Nums(_) => None,
        })
    }

    fn float(&self, name: &str, default: f32) -> f32 {
        self.nums(name).and_then(|v| v.first()).map(|&v| v as f32).unwrap_or(default)
    }

    fn int(&self, name: &str, default: u32) -> u32 {
        self.nums(name).and_then(|v| v.first()).map(|&v| v as u32).unwrap_or(default)
    }

    /// `Spectrum`-valued parameter, in whichever of pbrt's authoring forms
    /// this crate can represent: `"rgb name" [r g b]` (via
    /// `rgb_to_illustrative_spectrum`) or `"float name" [v]` (a flat
    /// `ConstantSpectrum`).
    fn spectrum(&self, name: &str, default: f32) -> Spectrum {
        match self.nums(name) {
            Some([r, g, b]) => rgb_to_illustrative_spectrum(*r as f32, *g as f32, *b as f32),
            Some([v]) => Spectrum::Constant(ConstantSpectrum::new(*v as f32)),
            _ => Spectrum::Constant(ConstantSpectrum::new(default)),
        }
    }

    fn point3(&self, name: &str, default: Point3) -> Point3 {
        match self.nums(name) {
            Some([x, y, z]) => Point3::new(*x as f32, *y as f32, *z as f32),
            _ => default,
        }
    }
}

/// Not real spectral upsampling (see the module doc comment) — just enough
/// wavelength variation that an RGB-authored pbrt scene doesn't render
/// completely grayscale. Blue at short wavelengths, green in the middle, red
/// at long, linearly blended between.
fn rgb_to_illustrative_spectrum(r: f32, g: f32, b: f32) -> Spectrum {
    Spectrum::PiecewiseLinear(PiecewiseLinearSpectrum::new(
        vec![360.0, 465.0, 550.0, 610.0, 830.0],
        vec![b, b, g, r, r],
    ))
}

// --- Graphics state ---

#[derive(Clone)]
struct GraphicsState {
    ctm: Transform,
    material: Material,
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            ctm: Transform::IDENTITY,
            // pbrt's default material is a mid-gray diffuse.
            material: Material::Diffuse(DiffuseMaterial::new(Spectrum::Constant(ConstantSpectrum::new(0.5)))),
        }
    }
}

struct PendingCamera {
    world_from_camera: Transform,
    fov: f32,
}

struct Parser<'a> {
    tokens: &'a [(Token, usize)],
    pos: usize,
    state: GraphicsState,
    state_stack: Vec<GraphicsState>,
    scene: Scene,
    width: u32,
    height: u32,
    camera: Option<PendingCamera>,
    in_world: bool,
}

/// Directives whose entire effect this renderer has nothing to configure
/// (fixed sampler/integrator/accelerator/filter/colorspace) or that affect
/// something this renderer doesn't model narrowly enough to matter
/// (`ReverseOrientation`) — parsed so ordinary scene files load, discarded
/// rather than acted on.
const IGNORED_WITH_PARAMS: &[&str] = &["Sampler", "Integrator", "Accelerator", "PixelFilter", "ColorSpace", "Option"];
const IGNORED_BARE: &[&str] = &["ReverseOrientation", "WorldEnd"];

impl<'a> Parser<'a> {
    fn new(tokens: &'a [(Token, usize)]) -> Self {
        Self {
            tokens,
            pos: 0,
            state: GraphicsState::default(),
            state_stack: Vec::new(),
            scene: Scene::new(),
            width: 640,
            height: 480,
            camera: None,
            in_world: false,
        }
    }

    fn line(&self) -> usize {
        self.tokens.get(self.pos).or_else(|| self.tokens.last()).map(|(_, l)| *l).unwrap_or(0)
    }

    fn syntax_err(&self, message: impl Into<String>) -> PbrtParseError {
        PbrtParseError::Syntax { line: self.line(), message: message.into() }
    }

    fn unsupported_err(&self, message: impl Into<String>) -> PbrtParseError {
        PbrtParseError::Unsupported { line: self.line(), message: message.into() }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos).map(|(t, _)| t)
    }

    fn next(&mut self) -> Option<&Token> {
        let t = self.tokens.get(self.pos).map(|(t, _)| t);
        self.pos += 1;
        t
    }

    fn expect_ident(&mut self) -> Result<String, PbrtParseError> {
        match self.next() {
            Some(Token::Ident(s)) => Ok(s.clone()),
            _ => Err(self.syntax_err("expected an identifier")),
        }
    }

    fn expect_str(&mut self) -> Result<String, PbrtParseError> {
        match self.next() {
            Some(Token::Str(s)) => Ok(s.clone()),
            _ => Err(self.syntax_err("expected a quoted string")),
        }
    }

    fn expect_num(&mut self) -> Result<f64, PbrtParseError> {
        match self.next() {
            Some(Token::Num(v)) => Ok(*v),
            _ => Err(self.syntax_err("expected a number")),
        }
    }

    fn expect_numbers(&mut self, count: usize) -> Result<Vec<f32>, PbrtParseError> {
        (0..count).map(|_| self.expect_num().map(|v| v as f32)).collect()
    }

    /// Consumes `[16 numbers]` or `16 numbers` (pbrt allows both forms for
    /// `Transform`/`ConcatTransform`), returning them in file order (which is
    /// column-major, matching `glam::Mat4::from_cols_array` directly).
    fn expect_matrix16(&mut self) -> Result<[f32; 16], PbrtParseError> {
        let bracketed = matches!(self.peek(), Some(Token::LBracket));
        if bracketed {
            self.next();
        }
        let values = self.expect_numbers(16)?;
        if bracketed && !matches!(self.next(), Some(Token::RBracket)) {
            return Err(self.syntax_err("expected ']' after matrix"));
        }
        Ok(values.try_into().unwrap())
    }

    /// Parses zero or more `"type name" value(s)` entries, stopping at the
    /// first token that isn't a `"type name"`-shaped string (i.e. the start
    /// of the next directive).
    fn parse_params(&mut self) -> Result<ParamList, PbrtParseError> {
        let mut params = Vec::new();
        while let Some(Token::Str(decl)) = self.peek() {
            if !decl.contains(' ') {
                break; // a plain quoted value, not a "type name" declaration — not ours to consume
            }
            let (ty, name) = decl
                .split_once(' ')
                .ok_or_else(|| self.syntax_err(format!("malformed parameter declaration '{decl}'")))?;
            let is_string_type = matches!(ty, "string" | "texture" | "bool");
            let name = name.to_string();
            self.next();

            let bracketed = matches!(self.peek(), Some(Token::LBracket));
            if bracketed {
                self.next();
            }
            let value = if is_string_type {
                let mut strs = Vec::new();
                while let Some(Token::Str(_)) = self.peek() {
                    strs.push(self.expect_str()?);
                    if !bracketed {
                        break;
                    }
                }
                ParamValue::Strs(strs)
            } else {
                let mut nums = Vec::new();
                while let Some(Token::Num(_)) = self.peek() {
                    nums.push(self.expect_num()?);
                    if !bracketed {
                        break;
                    }
                }
                ParamValue::Nums(nums)
            };
            if bracketed && !matches!(self.next(), Some(Token::RBracket)) {
                return Err(self.syntax_err(format!("expected ']' closing parameter '{name}'")));
            }
            params.push(Param { name, value });
        }
        Ok(ParamList(params))
    }

    fn skip_params(&mut self) -> Result<(), PbrtParseError> {
        self.parse_params().map(|_| ())
    }

    fn parse(mut self) -> Result<Scene, PbrtParseError> {
        while self.peek().is_some() {
            let directive = self.expect_ident()?;
            self.dispatch(&directive)?;
        }
        if self.scene.camera.is_none() {
            self.finish_camera();
        }
        Ok(self.scene)
    }

    fn dispatch(&mut self, directive: &str) -> Result<(), PbrtParseError> {
        if IGNORED_BARE.contains(&directive) {
            return Ok(());
        }
        if IGNORED_WITH_PARAMS.contains(&directive) {
            // These take a leading quoted type, then a param list.
            self.expect_str()?;
            self.skip_params()?;
            return Ok(());
        }

        match directive {
            "LookAt" => {
                let v = self.expect_numbers(9)?;
                let eye = Point3::new(v[0], v[1], v[2]);
                let look = Point3::new(v[3], v[4], v[5]);
                let up = Vector3::new(v[6], v[7], v[8]);
                self.state.ctm = self.state.ctm * Transform::look_at(eye, look, up).inverse();
            }
            "Translate" => {
                let v = self.expect_numbers(3)?;
                self.state.ctm = self.state.ctm * Transform::translate(Vector3::new(v[0], v[1], v[2]));
            }
            "Scale" => {
                let v = self.expect_numbers(3)?;
                self.state.ctm = self.state.ctm * Transform::scale(Vector3::new(v[0], v[1], v[2]));
            }
            "Rotate" => {
                let v = self.expect_numbers(4)?;
                self.state.ctm = self.state.ctm * Transform::rotate(v[0], Vector3::new(v[1], v[2], v[3]));
            }
            "Transform" => {
                self.state.ctm = Transform::new(glam::Mat4::from_cols_array(&self.expect_matrix16()?));
            }
            "ConcatTransform" => {
                self.state.ctm = self.state.ctm * Transform::new(glam::Mat4::from_cols_array(&self.expect_matrix16()?));
            }
            "Identity" => {
                self.state.ctm = Transform::IDENTITY;
            }

            "AttributeBegin" | "TransformBegin" => {
                self.state_stack.push(self.state.clone());
            }
            "AttributeEnd" | "TransformEnd" => {
                self.state = self
                    .state_stack
                    .pop()
                    .ok_or_else(|| self.syntax_err(format!("{directive} without a matching Begin")))?;
            }

            "Film" => {
                let ty = self.expect_str()?;
                let params = self.parse_params()?;
                if ty != "rgb" {
                    return Err(self.unsupported_err(format!("Film type '{ty}' not supported (only \"rgb\")")));
                }
                self.width = params.int("xresolution", self.width);
                self.height = params.int("yresolution", self.height);
            }
            "Camera" => {
                let ty = self.expect_str()?;
                let params = self.parse_params()?;
                if ty != "perspective" {
                    return Err(self.unsupported_err(format!("Camera type '{ty}' not supported (only \"perspective\")")));
                }
                // pbrt: the CTM at the time of the Camera directive is
                // world-from-camera's *inverse* (see `LookAt`'s handling).
                self.camera = Some(PendingCamera {
                    world_from_camera: self.state.ctm.inverse(),
                    fov: params.float("fov", 90.0),
                });
            }

            "WorldBegin" => {
                self.in_world = true;
                self.finish_camera();
                self.state = GraphicsState::default();
                self.state_stack.clear();
            }

            "Material" => {
                let ty = self.expect_str()?;
                let params = self.parse_params()?;
                self.state.material = self.build_material(&ty, &params)?;
            }

            "LightSource" => {
                let ty = self.expect_str()?;
                let params = self.parse_params()?;
                if ty != "point" {
                    return Err(self.unsupported_err(format!("LightSource type '{ty}' not supported (only \"point\")")));
                }
                let from = params.point3("from", Point3::ZERO);
                let intensity = params.spectrum("I", 1.0);
                let scale = params.float("scale", 1.0);
                let render_from_light = self.state.ctm * Transform::translate(Vector3::new(from.0.x, from.0.y, from.0.z));
                self.scene.add_light(Light::Point(PointLight::new(render_from_light, intensity, scale)));
            }

            "Shape" => {
                let ty = self.expect_str()?;
                let params = self.parse_params()?;
                if ty != "sphere" {
                    return Err(self.unsupported_err(format!("Shape type '{ty}' not supported (only \"sphere\")")));
                }
                let radius = params.float("radius", 1.0);
                let shape = Shape::Sphere(Sphere::new(radius, self.state.ctm));
                self.scene.add_primitive(Primitive::Geometric(GeometricPrimitive::new(shape, self.state.material.clone())));
            }

            "AreaLightSource" | "Texture" | "MakeNamedMaterial" | "NamedMaterial" | "ObjectBegin" | "ObjectEnd"
            | "ObjectInstance" | "MediumInterface" | "MakeNamedMedium" | "Include" | "Import" => {
                return Err(self.unsupported_err(format!("'{directive}' is not supported yet")));
            }

            other => {
                return Err(self.syntax_err(format!("unknown directive '{other}'")));
            }
        }
        Ok(())
    }

    fn build_material(&self, ty: &str, params: &ParamList) -> Result<Material, PbrtParseError> {
        match ty {
            "diffuse" => Ok(Material::Diffuse(DiffuseMaterial::new(params.spectrum("reflectance", 0.5)))),
            "conductor" => Ok(Material::Conductor(ConductorMaterial::new(
                params.spectrum("eta", 0.2),
                params.spectrum("k", 3.0),
            ))),
            "dielectric" => Ok(Material::Dielectric(DielectricMaterial::new(params.float("eta", 1.5)))),
            "" => {
                // pbrt's `Material ""` means "no material" (inherit — same as
                // just not issuing a Material directive at all here, since
                // there's no per-shape override system to reset).
                let _ = params.strs("reflectance"); // no-op read, keeps the param "used"
                Ok(self.state.material.clone())
            }
            other => Err(self.unsupported_err(format!("Material type '{other}' not supported"))),
        }
    }

    /// Builds the actual `PerspectiveCamera`+`RgbFilm` from whatever `Film`/
    /// `Camera` directives were seen (with pbrt's own defaults for whichever
    /// weren't) and installs it — called at `WorldBegin`, not when the
    /// `Camera` directive itself is parsed, since `Film`/`Camera` can appear
    /// in either order in a real file.
    fn finish_camera(&mut self) {
        if self.scene.camera.is_some() {
            return;
        }
        let PendingCamera { world_from_camera, fov } =
            self.camera.take().unwrap_or(PendingCamera { world_from_camera: Transform::IDENTITY, fov: 90.0 });

        let aspect = self.width as f32 / self.height as f32;
        let screen_window = if aspect > 1.0 {
            Bounds2 { min: Vec2::new(-aspect, -1.0), max: Vec2::new(aspect, 1.0) }
        } else {
            Bounds2 { min: Vec2::new(-1.0, -1.0 / aspect), max: Vec2::new(1.0, 1.0 / aspect) }
        };

        let film: Box<dyn crate::film::Film> = Box::new(RgbFilm::new(self.width, self.height));
        self.scene.set_camera(PerspectiveCamera::new(world_from_camera, film, fov, screen_window));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;

    #[test]
    fn parses_camera_and_film_regardless_of_order() {
        let src = r#"
            Film "rgb" "integer xresolution" [200] "integer yresolution" [100]
            LookAt 0 0 -5  0 0 0  0 1 0
            Camera "perspective" "float fov" [40]
            WorldBegin
        "#;
        let scene = parse_scene(src).expect("parse failed");
        let camera = scene.camera.expect("camera should be set");
        let res = camera.get_film().full_resolution();
        assert_eq!((res.x, res.y), (200, 100));
    }

    #[test]
    fn parses_shapes_lights_and_materials_with_transform_stack() {
        let src = r#"
            WorldBegin
            LightSource "point" "point3 from" [0 5 0] "float scale" [50]
            AttributeBegin
                Translate 1 0 0
                Material "diffuse" "float reflectance" [0.7]
                Shape "sphere" "float radius" [0.5]
            AttributeEnd
            Material "conductor"
            Shape "sphere"
        "#;
        let scene = parse_scene(src).expect("parse failed");
        assert_eq!(scene.lights.len(), 1);
        assert_eq!(scene.aggregate.primitives.len(), 2);
        match &scene.aggregate.primitives[0] {
            Primitive::Geometric(p) => assert!(matches!(p.material, Material::Diffuse(_))),
            _ => panic!("expected a geometric primitive"),
        }
        match &scene.aggregate.primitives[1] {
            Primitive::Geometric(p) => assert!(matches!(p.material, Material::Conductor(_))),
            _ => panic!("expected a geometric primitive"),
        }
    }

    #[test]
    fn attribute_end_restores_transform_after_block() {
        let src = r#"
            WorldBegin
            AttributeBegin
                Translate 5 0 0
            AttributeEnd
            Shape "sphere"
        "#;
        let scene = parse_scene(src).expect("parse failed");
        match &scene.aggregate.primitives[0] {
            Primitive::Geometric(p) => {
                let Shape::Sphere(s) = &p.shape;
                let center = s.render_from_object.apply_point(Point3::ZERO);
                assert!((center.0 - glam::Vec3::ZERO).length() < 1e-5, "translate should not have leaked past AttributeEnd");
            }
            _ => panic!("expected a geometric primitive"),
        }
    }

    #[test]
    fn unsupported_shape_type_is_a_clear_error() {
        let result = parse_scene("WorldBegin\nShape \"trianglemesh\"\n");
        assert!(matches!(result, Err(PbrtParseError::Unsupported { .. })));
    }

    #[test]
    fn unknown_directive_is_a_syntax_error() {
        let result = parse_scene("NotARealDirective\n");
        assert!(matches!(result, Err(PbrtParseError::Syntax { .. })));
    }

    #[test]
    fn rotate_scale_and_rgb_params_parse() {
        let src = r#"
            # a comment, and a scene with no explicit Camera/Film (both default)
            WorldBegin
            AttributeBegin
                Scale 2 2 2
                Rotate 90 0 1 0
                Material "conductor" "rgb eta" [0.2 0.3 1.1] "rgb k" [3.0 2.5 2.0]
                Shape "sphere" "float radius" [0.5]
            AttributeEnd
            LightSource "point" "rgb I" [1 0.8 0.6] "float scale" [10]
        "#;
        let scene = parse_scene(src).expect("parse failed");
        assert_eq!(scene.aggregate.primitives.len(), 1);
        assert_eq!(scene.lights.len(), 1);
        // Default camera/film still get constructed even with no Camera/Film directive.
        assert!(scene.camera.is_some());
    }

    #[test]
    fn ignored_directives_dont_break_parsing() {
        let src = r#"
            Sampler "halton" "integer pixelsamples" [128]
            Integrator "volpath" "integer maxdepth" [8]
            Accelerator "bvh"
            WorldBegin
            Shape "sphere"
        "#;
        let scene = parse_scene(src).expect("parse failed");
        assert_eq!(scene.aggregate.primitives.len(), 1);
    }

    #[test]
    fn example_cli_scene_file_parses() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../rspbr-cli/scenes/glass_and_metal.pbrt");
        let scene = parse_scene_file(&path).expect("example scene should parse");
        assert_eq!(scene.aggregate.primitives.len(), 5);
        assert_eq!(scene.lights.len(), 2);
        let res = scene.camera.unwrap().get_film().full_resolution();
        assert_eq!((res.x, res.y), (1920, 1080));
    }

    #[test]
    fn raytracing_weekend_scene_file_parses() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../rspbr-cli/scenes/raytracing_weekend.pbrt");
        let scene = parse_scene_file(&path).expect("raytracing_weekend.pbrt should parse");
        // 3 hero spheres + ground + a field of small scattered spheres.
        assert!(scene.aggregate.primitives.len() > 100, "expected a large scattered field of spheres");
        assert_eq!(scene.lights.len(), 2);
        let res = scene.camera.unwrap().get_film().full_resolution();
        assert_eq!((res.x, res.y), (1920, 1080));
    }
}
