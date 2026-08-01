//! Ch 3 — Geometry and Transformations.
//!
//! pbrt's `Vector3<T>` is generic over Float/Int via C++ templates. WGSL has no
//! generics, so the GPU side commits to concrete f32 vectors from the start — we
//! do the same host-side and build on `glam` rather than reimplementing a generic
//! vector type.

pub use glam::{Mat4, Vec2, Vec3, Vec3A};

/// A position. Distinct from [`Vector3`] so the type system catches the
/// mistake of e.g. transforming a point with `Transform::apply_vector` (which
/// silently drops translation) — pbrt keeps `Point3f`/`Vector3f` separate for
/// the same reason.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point3(pub Vec3);

/// A direction/offset. See [`Point3`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vector3(pub Vec3);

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
}

/// `Point3 - Point3 = Vector3` — the displacement between two positions.
impl std::ops::Sub for Point3 {
    type Output = Vector3;

    fn sub(self, rhs: Point3) -> Vector3 {
        Vector3(self.0 - rhs.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Point3,
    pub direction: Vector3,
    pub t_max: f32,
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
}
