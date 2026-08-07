//! Ch. 7 — Primitives and Intersection Acceleration.
//!
//! pbrt's BVH traversal is recursive pointer-based; WGSL has no recursion, so
//! traversal must be a stackless or fixed-stack loop over a flat node buffer.
//!
//! Open decision (see docs/pbrt-chapter-map.md): hand-roll traversal over a flat
//! buffer (closer to the book, portable to WebGPU) vs. delegate to wgpu's
//! experimental `RAY_QUERY` / acceleration-structure feature (less code,
//! native-only, unstable API). Not yet decided.
//!
//! v0 narrowing (Step 3): `Aggregate` is a flat linear scan over all primitives,
//! not a BVH — same `Primitive` interface a real BVH fills in later (it's itself
//! a `Primitive`, exactly like pbrt's `Aggregate`/`BVHAggregate`), so swapping the
//! scan for a tree later doesn't touch anything above this module.
//!
//! `Primitive` is an `enum`, not `dyn Trait`, same reasoning as `shapes::Shape`/
//! `material::Material` (see those modules' doc comments): `gpu_accel.rs` needs
//! to read a primitive's concrete `GeometricPrimitive` (shape + material) back
//! out to build GPU buffers, which `TaggedPointer`'s tagged-union nature
//! supports and `dyn Trait` doesn't.

use crate::geometry::{Bounds3, Ray};
use crate::material::Material;
use crate::shapes::{Shape, ShapeIntersection, SurfaceInteraction};

/// A [`ShapeIntersection`] plus the material bound to whichever [`Primitive`]
/// it came from. pbrt's real `SurfaceInteraction` carries a `material` field
/// directly, set in place by `GeometricPrimitive::Intersect` — a lightweight
/// `TaggedPointer` write. Rust's borrow checker doesn't let `SurfaceInteraction`
/// hold a borrowed `&dyn Material` without threading a lifetime through
/// `Shape` too (which doesn't know about materials at all), so instead
/// `Primitive::intersect` returns this wrapper, borrowed from whichever
/// primitive answered the query. Same information pbrt attaches in place,
/// carried alongside instead of inside.
pub struct PrimitiveIntersection<'a> {
    pub intr: SurfaceInteraction,
    pub t_hit: f32,
    pub material: &'a Material,
}

/// pbrt §7.1 — Primitive Interface. Deliberately shaped like `Shape` (pbrt: "the
/// Primitive interface is composed of only three methods, each of which
/// corresponds to a Shape method") — every method here just adds
/// scene-assembly bookkeeping (material/light/medium binding, aggregation) on
/// top of the equivalent `Shape` call. One variant per concrete primitive kind
/// — currently `GeometricPrimitive` and `NaiveAggregate` (itself a primitive,
/// same as pbrt's `Aggregate`) — dispatching via `match`, mirroring
/// `TaggedPointer::Dispatch`'s switch (see the module doc comment).
pub enum Primitive {
    Geometric(GeometricPrimitive),
    Aggregate(NaiveAggregate),
}

impl Primitive {
    /// Bounding box in rendering space. §7.1 `Bounds`.
    pub fn bounds(&self) -> Bounds3 {
        match self {
            Primitive::Geometric(p) => p.bounds(),
            Primitive::Aggregate(a) => a.bounds(),
        }
    }

    /// Closest intersection along `ray` before `t_max`, if any. §7.1 `Intersect`.
    pub fn intersect(&self, ray: &Ray, t_max: f32) -> Option<PrimitiveIntersection<'_>> {
        match self {
            Primitive::Geometric(p) => p.intersect(ray, t_max),
            Primitive::Aggregate(a) => a.intersect(ray, t_max),
        }
    }

    /// Existence-only intersection test (shadow rays). §7.1 `IntersectP`.
    pub fn intersect_p(&self, ray: &Ray, t_max: f32) -> bool {
        match self {
            Primitive::Geometric(p) => p.intersect_p(ray, t_max),
            Primitive::Aggregate(a) => a.intersect_p(ray, t_max),
        }
    }
}

/// pbrt §7.1.1 — `GeometricPrimitive`: binds a `Shape` to the rest of what a
/// scene needs to know about it.
///
/// pbrt's real `GeometricPrimitive` also carries `material`, `areaLight`,
/// `mediumInterface`, and an optional alpha texture. All four are cut here as
/// whole missing subsystems, not narrowed: there's no `Material`/BSDF type yet
/// (that's Step 5), no area lights (v0's only light is `PointLight`, Step 6, no
/// area-light emission), no participating media (Ch 11 deferred entirely), and
/// no texture system (Ch 10). That makes `intersect`/`intersect_p` a plain
/// passthrough to `Shape` for now — the point of splitting `Primitive` out from
/// `Shape` at all is that this struct grows a `material`/`area_light` field
/// later without changing anything that calls `Primitive::intersect`.
pub struct GeometricPrimitive {
    pub shape: Shape,
    pub material: Material,
}

impl GeometricPrimitive {
    pub fn new(shape: Shape, material: Material) -> Self {
        Self { shape, material }
    }
}

impl GeometricPrimitive {
    fn bounds(&self) -> Bounds3 {
        self.shape.bounds()
    }

    fn intersect(&self, ray: &Ray, t_max: f32) -> Option<PrimitiveIntersection<'_>> {
        let ShapeIntersection { intr, t_hit } = self.shape.intersect(ray, t_max)?;
        Some(PrimitiveIntersection {
            intr,
            t_hit,
            material: &self.material,
        })
    }

    fn intersect_p(&self, ray: &Ray, t_max: f32) -> bool {
        self.shape.intersect_p(ray, t_max)
    }
}

/// pbrt §7.1 — `NaiveAggregate`: itself a `Primitive`
/// Will later be replaced by an acceleration structure like a BVH.
/// Right now it's just a grouping of Primitives.
#[derive(Default)]
pub struct NaiveAggregate {
    pub primitives: Vec<Primitive>,
}

impl NaiveAggregate {
    pub fn new(primitives: Vec<Primitive>) -> Self {
        Self { primitives }
    }

    pub fn bounds(&self) -> Bounds3 {
        self.primitives
            .iter()
            .map(|p| p.bounds())
            .reduce(|acc, bounds| acc.union(&bounds))
            .unwrap_or(Bounds3::EMPTY)
    }

    pub fn intersect(&self, ray: &Ray, t_max: f32) -> Option<PrimitiveIntersection<'_>> {
        self.primitives.iter().fold(None, |closest, p| {
            let current_t_max = closest.as_ref().map_or(t_max, |c| c.t_hit);
            p.intersect(ray, current_t_max).or(closest)
        })
    }

    pub fn intersect_p(&self, ray: &Ray, t_max: f32) -> bool {
        self.primitives.iter().any(|p| p.intersect_p(ray, t_max))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Point3, Transform, Vector3};
    use crate::material::DiffuseMaterial;
    use crate::shapes::Sphere;
    use crate::spectrum::{ConstantSpectrum, Spectrum};

    fn white_material() -> Material {
        Material::Diffuse(DiffuseMaterial::new(Spectrum::Constant(ConstantSpectrum::new(0.8))))
    }

    fn sphere_at(x: f32, radius: f32) -> Primitive {
        Primitive::Geometric(GeometricPrimitive::new(
            Shape::Sphere(Sphere::new(radius, Transform::translate(Vector3::new(x, 0.0, 0.0)))),
            white_material(),
        ))
    }

    fn sphere_off_axis(radius: f32) -> Primitive {
        Primitive::Geometric(GeometricPrimitive::new(
            Shape::Sphere(Sphere::new(
                radius,
                Transform::translate(Vector3::new(0.0, 1000.0, 0.0)),
            )),
            white_material(),
        ))
    }

    fn ray_along_x() -> Ray {
        Ray {
            origin: Point3::new(-100.0, 0.0, 0.0),
            direction: Vector3::new(1.0, 0.0, 0.0),
        }
    }

    #[test]
    fn empty_aggregate_bounds_is_empty() {
        let aggregate = NaiveAggregate::new(vec![]);
        assert_eq!(aggregate.bounds(), Bounds3::EMPTY);
    }

    #[test]
    fn bounds_is_union_of_primitives() {
        let aggregate = NaiveAggregate::new(vec![sphere_at(-5.0, 1.0), sphere_at(5.0, 1.0)]);
        let bounds = aggregate.bounds();
        assert!((bounds.min.0.x - -6.0).abs() < 1e-4);
        assert!((bounds.max.0.x - 6.0).abs() < 1e-4);
    }

    #[test]
    fn empty_aggregate_never_hits() {
        let aggregate = NaiveAggregate::new(vec![]);
        let ray = ray_along_x();
        assert!(aggregate.intersect(&ray, f32::INFINITY).is_none());
        assert!(!aggregate.intersect_p(&ray, f32::INFINITY));
    }

    #[test]
    fn intersect_finds_closest_of_several_hits() {
        // Ray travels along +x from far behind; three spheres lie in its path at
        // x = -5, 0, 5. The closest hit should be the one at x = -5, regardless
        // of the order the primitives were inserted in.
        let aggregate = NaiveAggregate::new(vec![
            sphere_at(5.0, 1.0),
            sphere_at(-5.0, 1.0),
            sphere_at(0.0, 1.0),
        ]);
        let ray = ray_along_x();

        let hit = aggregate.intersect(&ray, f32::INFINITY).expect("should hit");
        assert!((hit.intr.p.0.x - -6.0).abs() < 1e-4);
    }

    #[test]
    fn intersect_p_true_when_anything_is_hit() {
        let aggregate = NaiveAggregate::new(vec![sphere_at(0.0, 1.0)]);
        let ray = ray_along_x();
        assert!(aggregate.intersect_p(&ray, f32::INFINITY));
    }

    #[test]
    fn intersect_p_false_when_nothing_is_hit() {
        let aggregate = NaiveAggregate::new(vec![sphere_off_axis(1.0)]);
        let ray = ray_along_x();
        assert!(!aggregate.intersect_p(&ray, f32::INFINITY));
    }

    #[test]
    fn respects_t_max() {
        // The hit at x = -5 is at t = 95 along this ray; a t_max short of that
        // should reject it entirely, not just fail to find it as "closest".
        let aggregate = NaiveAggregate::new(vec![sphere_at(-5.0, 1.0)]);
        let ray = ray_along_x();
        assert!(aggregate.intersect(&ray, 90.0).is_none());
        assert!(!aggregate.intersect_p(&ray, 90.0));
    }
}
