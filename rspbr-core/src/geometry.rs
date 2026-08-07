//! Ch 3 — Geometry and Transformations.
//!
//! pbrt's `Vector3<T>` is generic over Float/Int via C++ templates. WGSL has no
//! generics, so the GPU side commits to concrete f32 vectors from the start — we
//! do the same host-side and build on `glam` rather than reimplementing a generic
//! vector type.

use std::ops::{Deref, DerefMut};
pub use glam::{Mat4, Vec2, Vec3, Vec3A, Vec4};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point2(pub Vec2);

impl Point2 {
    pub const ZERO: Self = Self(Vec2::ZERO);

    pub fn new(x: f32, y: f32) -> Self {
        Self(Vec2::new(x, y))
    }
}

/// A position. Distinct from [`Vector3`] so the type system catches the
/// mistake of e.g. transforming a point with `Transform::apply_vector` (which
/// silently drops translation) — pbrt keeps `Point3f`/`Vector3f` separate for
/// the same reason.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point3(pub Vec3);

/// A direction/offset. See [`Point3`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vector3(pub Vec3);

impl Deref for Vector3 {
    type Target = Vec3;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Vector3 {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// A surface normal. Distinct from [`Vector3`] because it transforms
/// differently under non-uniform scale (inverse-transpose — see
/// [`Transform::apply_normal`]) — pbrt keeps `Normal3f` separate from
/// `Vector3f` for the same reason. Converts explicitly to `Vector3` (via
/// `.into()`) at call sites that need a plain direction, mirroring pbrt's own
/// `Vector3f(ns)` casts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Normal3(pub Vec3);

impl Normal3 {
    pub const ZERO: Self = Self(Vec3::ZERO);

    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self(Vec3::new(x, y, z))
    }

    pub fn normalize(self) -> Self {
        Self(self.0.normalize())
    }
}

impl From<Normal3> for Vector3 {
    fn from(n: Normal3) -> Self {
        Vector3(n.0)
    }
}

impl Point3 {
    pub const ZERO: Self = Self(Vec3::ZERO);

    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self(Vec3::new(x, y, z))
    }

    pub fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }

    pub fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }
}

impl Vector3 {
    pub const ZERO: Self = Self(Vec3::ZERO);

    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self(Vec3::new(x, y, z))
    }

    pub fn normalize(self) -> Self {
        Self(self.0.normalize())
    }

    /// True when `self` and `other` (assumed to be in the same local shading
    /// frame) lie on the same side of the frame's `z = 0` plane.
    pub fn same_hemisphere(self, other: Self) -> bool {
        self.0.z * other.0.z > 0.0
    }
}

/// An orthonormal coordinate frame, used to convert between world/render
/// space and local shading space (where the frame's `z` axis is the shading
/// normal) — used by the upcoming `Bsdf`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub x: Vector3,
    pub y: Vector3,
    pub z: Vector3,
}

impl Frame {
    /// Builds a frame from a single (assumed already normalized-ish) `z`
    /// axis, picking an arbitrary `x`/`y` perpendicular to it and to each
    /// other. Uses the branchless construction from Duff, Burgess, Christensen,
    /// Hery, Kensler, Liani, and Villemin, "Building an Orthonormal Basis,
    /// Revisited" (JCGT 2017) — same one pbrt-v4 uses for `CoordinateSystem`.
    /// See pbrt-v4 book, §3.7 "Frames":
    /// <https://pbr-book.org/4ed/Geometry_and_Transformations/Frames>
    pub fn from_z(z: Vector3) -> Self {
        let z = z.normalize();
        let sign = 1.0_f32.copysign(z.0.z);
        let a = -1.0 / (sign + z.0.z);
        let b = z.0.x * z.0.y * a;
        let x = Vector3::new(1.0 + sign * z.0.x * z.0.x * a, sign * b, -sign * z.0.x);
        let y = Vector3::new(b, sign + z.0.y * z.0.y * a, -z.0.y);
        Self { x, y, z }
    }

    /// Builds a frame directly from its `x` and `z` axes (`y` is derived as
    /// `cross(z, x)`), rather than constructing an arbitrary `x`/`y` from `z`
    /// alone like [`Frame::from_z`]. Used when a real tangent direction is
    /// available (e.g. `dpdu`) and should be preserved, instead of picking one
    /// arbitrarily — pbrt's `Frame::FromXZ`. Assumes `x` and `z` are already
    /// unit length and mutually orthogonal; doesn't re-orthogonalize them.
    pub fn from_xz(x: Vector3, z: Vector3) -> Self {
        Self {
            x,
            y: Vector3(z.0.cross(x.0)),
            z,
        }
    }

    /// World/render space -> local frame space.
    pub fn to_local(&self, v: Vector3) -> Vector3 {
        Vector3::new(v.0.dot(self.x.0), v.0.dot(self.y.0), v.0.dot(self.z.0))
    }

    /// Local frame space -> world/render space.
    pub fn from_local(&self, v: Vector3) -> Vector3 {
        Vector3(self.x.0 * v.0.x + self.y.0 * v.0.y + self.z.0 * v.0.z)
    }
}

/// `Point3 - Point3 = Vector3` — the displacement between two positions.
impl std::ops::Sub for Point3 {
    type Output = Vector3;

    fn sub(self, rhs: Point3) -> Vector3 {
        Vector3(self.0 - rhs.0)
    }
}

/// `Point3 + Vector3 = Point3` — offsetting a position, e.g. spawning a ray
/// origin along a surface normal.
impl std::ops::Add<Vector3> for Point3 {
    type Output = Point3;

    fn add(self, rhs: Vector3) -> Point3 {
        Point3(self.0 + rhs.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Point3,
    pub direction: Vector3,
    // pub t_max: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds2 {
    pub min: Vec2,
    pub max: Vec2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds3 {
    pub min: Point3,
    pub max: Point3,
}

impl Bounds3 {
    pub const EMPTY: Self = Self {
        min: Point3(Vec3::splat(f32::INFINITY)),
        max: Point3(Vec3::splat(f32::NEG_INFINITY)),
    };

    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn union_point(&self, p: Point3) -> Self {
        Self {
            min: self.min.min(p),
            max: self.max.max(p),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub m: Mat4,
    pub m_inv: Mat4,
}

impl Transform {
    pub fn new(m: Mat4) -> Self {
        Self {
            m,
            m_inv: m.inverse(),
        }
    }

    pub const IDENTITY: Self = Self {
        m: Mat4::IDENTITY,
        m_inv: Mat4::IDENTITY,
    };

    pub fn translate(delta: Vector3) -> Self {
        Self::new(Mat4::from_translation(delta.0))
    }

    pub fn scale(s: Vector3) -> Self {
        Self::new(Mat4::from_scale(s.0))
    }

    /// `angle` in degrees, about `axis` (need not be normalized).
    pub fn rotate(angle: f32, axis: Vector3) -> Self {
        Self::new(Mat4::from_axis_angle(axis.0.normalize(), angle.to_radians()))
    }

    /// pbrt's `LookAt(pos, look, up)`: the camera-to-world transform for a
    /// camera at `eye` looking toward `look`, with `up` (need not be exactly
    /// perpendicular to the view direction) resolving the roll around it.
    /// Columns are the resulting right/up/forward basis plus `eye`.
    pub fn look_at(eye: Point3, look: Point3, up: Vector3) -> Self {
        let dir = (look - eye).normalize();
        let right = up.normalize().0.cross(dir.0).normalize();
        let new_up = dir.0.cross(right);
        Self::new(Mat4::from_cols(
            Vec4::new(right.x, right.y, right.z, 0.0),
            Vec4::new(new_up.x, new_up.y, new_up.z, 0.0),
            Vec4::new(dir.0.x, dir.0.y, dir.0.z, 0.0),
            Vec4::new(eye.0.x, eye.0.y, eye.0.z, 1.0),
        ))
    }

    /// pbrt's `Perspective(fov, n, f)`: projects camera space onto the screen
    /// plane, mapping z=n to 0 and z=f to 1 (before the perspective divide baked
    /// into `apply_point`'s use of `Mat4::transform_point3`), and scaling x/y by
    /// the field of view. `fov` is in degrees.
    pub fn perspective(fov: f32, n: f32, f: f32) -> Self {
        let persp = Mat4::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, f / (f - n), 1.0),
            Vec4::new(0.0, 0.0, -f * n / (f - n), 0.0),
        );

        let inv_tan_ang = 1.0 / (fov.to_radians() / 2.0).tan();
        Self::scale(Vector3::new(inv_tan_ang, inv_tan_ang, 1.0)) * Self::new(persp)
    }

    /// Points translate; use this for positions.
    pub fn apply_point(&self, p: Point3) -> Point3 {
        Point3(self.m.transform_point3(p.0))
    }

    /// Vectors don't translate; use this for directions.
    pub fn apply_vector(&self, v: Vector3) -> Vector3 {
        Vector3(self.m.transform_vector3(v.0))
    }

    /// Normals transform by the inverse-transpose of the matrix that transforms
    /// points, *not* the same matrix as `apply_vector` — otherwise a normal stops
    /// being perpendicular to its surface under non-uniform scale. `self.m_inv` is
    /// already stored, so this is `(m_inv)^T` applied as a direction (no
    /// translation). Caller normalizes afterward if needed — this can change
    /// length under scale.
    pub fn apply_normal(&self, n: Normal3) -> Normal3 {
        Normal3(self.m_inv.transpose().transform_vector3(n.0))
    }

    pub fn inverse(&self) -> Self {
        Self::new(self.m_inv)
    }

    /// pbrt's `CameraTransform::RenderFromCamera(Ray)` overload: transform
    /// `origin` as a point and `direction` as a vector — the two halves of a
    /// ray don't transform the same way.
    pub fn apply_ray(&self, ray: Ray) -> Ray {
        Ray {
            origin: self.apply_point(ray.origin),
            direction: self.apply_vector(ray.direction),
            ..ray
        }
    }

    /// Transforms a bounding box by transforming all 8 corners and taking their
    /// union — pbrt's `Transform::operator()(const Bounds3f&)`. A rotation turns
    /// an axis-aligned box into a non-axis-aligned one, so the result is the
    /// tightest axis-aligned box *containing* the rotated box, not necessarily
    /// the tightest possible bound of whatever geometry the box originally
    /// enclosed (see `Sphere::Bounds` in the book: it doesn't special-case this
    /// looseness even though a sphere's true bound doesn't grow under rotation).
    pub fn apply_bounds(&self, b: Bounds3) -> Bounds3 {
        let corners = [
            Point3::new(b.min.0.x, b.min.0.y, b.min.0.z),
            Point3::new(b.max.0.x, b.min.0.y, b.min.0.z),
            Point3::new(b.min.0.x, b.max.0.y, b.min.0.z),
            Point3::new(b.min.0.x, b.min.0.y, b.max.0.z),
            Point3::new(b.min.0.x, b.max.0.y, b.max.0.z),
            Point3::new(b.max.0.x, b.min.0.y, b.max.0.z),
            Point3::new(b.max.0.x, b.max.0.y, b.min.0.z),
            Point3::new(b.max.0.x, b.max.0.y, b.max.0.z),
        ];

        let mut result = Bounds3::EMPTY;
        for corner in corners {
            result = result.union_point(self.apply_point(corner));
        }
        result
    }
}

/// Composing two transforms multiplies `m` in the same order, but `m_inv` in
/// *reverse* order: `(a ∘ b)⁻¹ = b⁻¹ ∘ a⁻¹`.
impl std::ops::Mul for Transform {
    type Output = Transform;

    fn mul(self, rhs: Transform) -> Transform {
        Transform {
            m: self.m * rhs.m,
            m_inv: rhs.m_inv * self.m_inv,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_point_approx_eq(a: Point3, b: Point3) {
        assert!((a.0 - b.0).length() < 1e-5, "{a:?} != {b:?}");
    }

    fn assert_vector_approx_eq(a: Vector3, b: Vector3) {
        assert!((a.0 - b.0).length() < 1e-5, "{a:?} != {b:?}");
    }

    #[test]
    fn identity_is_noop() {
        let p = Point3::new(1.0, 2.0, 3.0);
        let v = Vector3::new(1.0, 2.0, 3.0);
        assert_point_approx_eq(Transform::IDENTITY.apply_point(p), p);
        assert_vector_approx_eq(Transform::IDENTITY.apply_vector(v), v);
    }

    #[test]
    fn translate_moves_points_not_vectors() {
        let t = Transform::translate(Vector3::new(1.0, 2.0, 3.0));
        let p = Point3::new(1.0, 1.0, 1.0);
        let v = Vector3::new(1.0, 1.0, 1.0);
        assert_point_approx_eq(t.apply_point(p), Point3::new(2.0, 3.0, 4.0));
        assert_vector_approx_eq(t.apply_vector(v), v);
    }

    #[test]
    fn scale_scales_points_and_vectors() {
        let s = Transform::scale(Vector3::new(2.0, -1.0, 0.5));
        let p = Point3::new(3.0, 4.0, 6.0);
        let v = Vector3::new(3.0, 4.0, 6.0);
        let expected_p = Point3::new(6.0, -4.0, 3.0);
        let expected_v = Vector3::new(6.0, -4.0, 3.0);
        assert_point_approx_eq(s.apply_point(p), expected_p);
        assert_vector_approx_eq(s.apply_vector(v), expected_v);
    }

    #[test]
    fn compose_applies_rhs_first() {
        let translate = Transform::translate(Vector3::new(1.0, 0.0, 0.0));
        let scale = Transform::scale(Vector3::new(2.0, 2.0, 2.0));
        let p = Point3::new(1.0, 1.0, 1.0);

        // (translate * scale) applies scale first, then translate.
        let composed = translate * scale;
        assert_point_approx_eq(composed.apply_point(p), Point3::new(3.0, 2.0, 2.0));
    }

    #[test]
    fn apply_bounds_translates() {
        let t = Transform::translate(Vector3::new(1.0, 2.0, 3.0));
        let b = Bounds3 {
            min: Point3::new(-1.0, -1.0, -1.0),
            max: Point3::new(1.0, 1.0, 1.0),
        };
        let transformed = t.apply_bounds(b);
        assert_point_approx_eq(transformed.min, Point3::new(0.0, 1.0, 2.0));
        assert_point_approx_eq(transformed.max, Point3::new(2.0, 3.0, 4.0));
    }

    #[test]
    fn apply_bounds_loosens_under_rotation() {
        // A 45-degree rotation about Z turns the axis-aligned box into a
        // diamond; its axis-aligned bounding box is strictly larger than the
        // original, even though the box's "true" extent didn't grow.
        let t = Transform::new(Mat4::from_rotation_z(45.0_f32.to_radians()));
        let b = Bounds3 {
            min: Point3::new(-1.0, -1.0, -1.0),
            max: Point3::new(1.0, 1.0, 1.0),
        };
        let transformed = t.apply_bounds(b);
        assert!(transformed.max.0.x > b.max.0.x + 1e-3);
        assert!(transformed.max.0.y > b.max.0.y + 1e-3);
    }

    #[test]
    fn rotate_90_about_y_maps_plus_z_to_plus_x() {
        let r = Transform::rotate(90.0, Vector3::new(0.0, 1.0, 0.0));
        assert_vector_approx_eq(r.apply_vector(Vector3::new(0.0, 0.0, 1.0)), Vector3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn look_at_maps_eye_to_itself_and_looks_toward_look() {
        let eye = Point3::new(0.0, 0.0, -5.0);
        let look = Point3::new(0.0, 0.0, 0.0);
        let camera_to_world = Transform::look_at(eye, look, Vector3::new(0.0, 1.0, 0.0));

        // The camera origin maps to `eye`, and +z in camera space (pbrt's
        // forward axis) maps to the normalized eye->look direction.
        assert_point_approx_eq(camera_to_world.apply_point(Point3::ZERO), eye);
        assert_vector_approx_eq(
            camera_to_world.apply_vector(Vector3::new(0.0, 0.0, 1.0)),
            Vector3::new(0.0, 0.0, 1.0),
        );
    }

    #[test]
    fn compose_inverse_matches_reversed_inverses() {
        let translate = Transform::translate(Vector3::new(1.0, 2.0, 3.0));
        let scale = Transform::scale(Vector3::new(2.0, 3.0, 4.0));
        let composed = translate * scale;

        let p = Point3::new(5.0, 6.0, 7.0);
        let forward = composed.apply_point(p);
        let back = Point3(composed.m_inv.transform_point3(forward.0));
        assert_point_approx_eq(back, p);
    }
}
