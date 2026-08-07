//! Ch 6 — Shapes.
//!
//! v0 narrowing (see docs/pbrt-chapter-map.md, Step 2): sphere only (§6.2), no
//! triangle meshes yet. `Shape` itself is narrowed to the ray-intersection core —
//! §6.1's `NormalBounds`/`Sample`/`PDF` are the area-light importance-sampling half
//! of the interface (backing `AreaLight`'s default `Sample()`); v0's only light is
//! `PointLight` (Step 6, no area lights), so that's a whole subsystem cut, not a
//! narrowing of something else depends on.
//!
//! `Shape` is a Rust `enum`, not `dyn Trait`: pbrt's `TaggedPointer` is a tagged
//! union (type index + pointer), so anything holding one can always recover the
//! concrete type/data — `dyn Trait` only gives dispatch, not that introspection
//! (see docs/pbrt-chapter-map.md's Ch 7 "New open decision", resolved 2026-08-07).
//! An `enum` + `match` gives both, same as the already-planned `BxDF` dispatch
//! pattern (Ch 9's doc note) — needed here specifically because `gpu_accel.rs`
//! has to read a primitive's concrete shape data back out to build its GPU
//! acceleration structure, which a `dyn Shape` can't support.

use crate::geometry::{Bounds3, Normal3, Point3, Ray, Transform, Vector3};
use glam::Vec3;

/// Host-side triangle mesh, flattened to buffers before upload to the GPU.
///
/// Not wired into `Shape` yet — v0 (Step 2) is sphere-only per
/// docs/pbrt-chapter-map.md; triangle meshes (§6.5) come back once the pipeline
/// works end to end.
pub struct TriangleMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
}

/// Minimal placeholder for pbrt's `SurfaceInteraction` (interaction.h) — the real
/// struct also carries uv, dpdu/dpdv, shading geometry, and material/light
/// pointers, none of which exist yet (Ch 9/10/12). Grows as those chapters land;
/// lives here for now since `Shape` is its only consumer so far.
pub struct SurfaceInteraction {
    pub p: Point3,
    pub n: Normal3,
}

/// §6.1 `ShapeIntersection`: a hit plus how far along the ray it occurred.
pub struct ShapeIntersection {
    pub intr: SurfaceInteraction,
    pub t_hit: f32,
}

/// pbrt §6.1 — Shape Interface, narrowed to the ray-intersection core for v0 (see
/// module doc comment for what's cut and why, including why this is an `enum`
/// rather than `dyn Trait`). One variant per concrete shape — currently just
/// `Sphere` — dispatching via `match`, mirroring `TaggedPointer::Dispatch`'s
/// switch. `Send + Sync` come for free as long as every variant's payload is
/// (true here — see `spectrum::Spectrum`'s doc comment for the general rule
/// this project follows for its remaining `dyn Trait` interfaces).
pub enum Shape {
    Sphere(Sphere),
}

impl Shape {
    /// Axis-aligned bounding box, in rendering space. §6.1 `Bounds`.
    pub fn bounds(&self) -> Bounds3 {
        match self {
            Shape::Sphere(s) => s.bounds(),
        }
    }

    /// Closest intersection along `ray` before `t_max`, if any. §6.1 `Intersect`.
    pub fn intersect(&self, ray: &Ray, t_max: f32) -> Option<ShapeIntersection> {
        match self {
            Shape::Sphere(s) => s.intersect(ray, t_max),
        }
    }

    /// Existence-only intersection test. pbrt notes this can be cheaper than
    /// `intersect` when the caller doesn't need hit details (e.g. shadow rays).
    /// §6.1 `IntersectP`.
    pub fn intersect_p(&self, ray: &Ray, t_max: f32) -> bool {
        match self {
            Shape::Sphere(s) => s.intersect_p(ray, t_max),
        }
    }
}

struct QuadricIntersection {
    t_hit: f32,
    object_point: Point3,
    phi: f32,
}

/// pbrt §6.2 — Sphere.
///
/// Always unit-radius-at-the-origin in object space, like pbrt's real `Sphere` —
/// world/render placement comes entirely from `render_from_object`, not a stored
/// center. That's the general pattern every future `Shape` impl (triangles
/// included) follows, so it's kept even though only one shape exists yet.
///
/// Narrowed to a full sphere for v0: pbrt's partial-sphere clipping fields
/// (`z_min`/`z_max`/`theta_z_min`/`theta_z_max`/`phi_max`) are cut. That's this
/// *implementation* being simplified, not the `Shape` trait — add them back if a
/// scene ever needs a partial sphere.
pub struct Sphere {
    pub radius: f32,
    pub render_from_object: Transform,
    pub object_from_render: Transform,
}

impl Sphere {
    pub fn new(radius: f32, render_from_object: Transform) -> Self {
        let object_from_render = render_from_object.inverse();
        Self {
            radius,
            render_from_object,
            object_from_render,
        }
    }
}

impl Sphere {
    fn basic_intersect(&self, ray: &Ray, t_max: f32) -> Option<QuadricIntersection> {
        // Transform ray origin and direction to object space.
        let ray_object = self.object_from_render.apply_ray(*ray);
        let o = ray_object.origin.0;
        let d = ray_object.direction.0;

        // Ray-sphere quadratic: |o + t*d|^2 = r^2 => a*t^2 + b*t + c = 0.
        //
        // Shortcut taken here vs. the book: pbrt computes the discriminant as
        // 4*a*(r + |v|)*(r - |v|) (v = vector from sphere center to the ray's
        // closest approach) specifically to avoid catastrophic cancellation when
        // b^2 and 4ac are close in magnitude (grazing rays, or spheres far from
        // the ray origin). We use the plain textbook b^2 - 4ac below instead. If
        // spheres ever show intersection artifacts at grazing angles or long
        // distances, this is the first place to revisit.
        let a = d.dot(d);
        let b = 2.0 * d.dot(o);
        let c = o.dot(o) - self.radius * self.radius;

        let discriminant = b * b - 4.0 * a * c;
        if discriminant < 0.0 {
            return None;
        }
        let sqrt_discriminant = discriminant.sqrt();
        let t0 = (-b - sqrt_discriminant) / (2.0 * a);
        let t1 = (-b + sqrt_discriminant) / (2.0 * a); // t0 <= t1 since a >= 0.

        // Nearest root that's in front of the ray and before t_max.
        let t_shape_hit = if t0 > 0.0 && t0 < t_max {
            t0
        } else if t1 > 0.0 && t1 < t_max {
            t1
        } else {
            return None;
        };

        // Hit position, reprojected onto the sphere surface to counteract the
        // floating-point error accumulated by the quadratic solve.
        let mut p_hit = o + t_shape_hit * d;
        p_hit *= self.radius / p_hit.length();

        let mut phi = p_hit.y.atan2(p_hit.x);
        if phi < 0.0 {
            phi += std::f32::consts::TAU;
        }

        Some(QuadricIntersection {
            t_hit: t_shape_hit,
            object_point: Point3(p_hit),
            phi,
        })
    }

    /// `_ray` is unused for now — pbrt's real version uses it to store `wo` (and
    /// `time`) on the interaction, but this crate's `SurfaceInteraction` doesn't
    /// carry those yet (they land with Ch 9's BSDF). Kept in the signature so
    /// adding them later doesn't require threading `ray` back in from callers.
    fn interaction_from_intersection(
        isect: &QuadricIntersection,
        _ray: &Ray,
        render_from_object: &Transform,
    ) -> SurfaceInteraction {
        // A sphere is centered at the object-space origin, so the outward
        // object-space normal at any surface point is just that point's own
        // direction from the origin.
        let n_object = Normal3((isect.object_point - Point3::ZERO).normalize().0);

        SurfaceInteraction {
            p: render_from_object.apply_point(isect.object_point),
            n: render_from_object.apply_normal(n_object).normalize(),
        }
    }
}

impl Sphere {
    pub fn bounds(&self) -> Bounds3 {
        self.render_from_object.apply_bounds(Bounds3 {
            min: Point3::new(-self.radius, -self.radius, -self.radius),
            max: Point3::new( self.radius,  self.radius,  self.radius),
        })
    }

    pub fn intersect(&self, ray: &Ray, t_max: f32) -> Option<ShapeIntersection> {
        let isect = self.basic_intersect(ray, t_max)?;
        let intr = Sphere::interaction_from_intersection(&isect, ray, &self.render_from_object);
        let shape_intersection = ShapeIntersection {
            intr,
            t_hit: isect.t_hit,
        };
        Some(shape_intersection)
    }

    pub fn intersect_p(&self, ray: &Ray, t_max: f32) -> bool {
        self.basic_intersect(ray, t_max).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_point_approx_eq(a: Point3, b: Point3) {
        assert!((a.0 - b.0).length() < 1e-4, "{a:?} != {b:?}");
    }

    fn assert_normal_approx_eq(a: Normal3, b: Normal3) {
        assert!((a.0 - b.0).length() < 1e-4, "{a:?} != {b:?}");
    }

    #[test]
    fn bounds_at_origin() {
        let sphere = Sphere::new(2.0, Transform::IDENTITY);
        let bounds = sphere.bounds();
        assert_point_approx_eq(bounds.min, Point3::new(-2.0, -2.0, -2.0));
        assert_point_approx_eq(bounds.max, Point3::new(2.0, 2.0, 2.0));
    }

    #[test]
    fn bounds_follow_translation() {
        let sphere = Sphere::new(1.0, Transform::translate(Vector3::new(5.0, 0.0, 0.0)));
        let bounds = sphere.bounds();
        assert_point_approx_eq(bounds.min, Point3::new(4.0, -1.0, -1.0));
        assert_point_approx_eq(bounds.max, Point3::new(6.0, 1.0, 1.0));
    }

    #[test]
    fn ray_hits_sphere_from_outside() {
        let sphere = Sphere::new(1.0, Transform::IDENTITY);
        let ray = Ray {
            origin: Point3::new(0.0, 0.0, 5.0),
            direction: Vector3::new(0.0, 0.0, -1.0),
        };

        let hit = sphere.intersect(&ray, f32::INFINITY).expect("should hit");
        assert!((hit.t_hit - 4.0).abs() < 1e-4);
        assert_point_approx_eq(hit.intr.p, Point3::new(0.0, 0.0, 1.0));
        assert_normal_approx_eq(hit.intr.n, Normal3::new(0.0, 0.0, 1.0));
        assert!(sphere.intersect_p(&ray, f32::INFINITY));
    }

    #[test]
    fn ray_misses_sphere() {
        let sphere = Sphere::new(1.0, Transform::IDENTITY);
        let ray = Ray {
            origin: Point3::new(0.0, 5.0, 5.0),
            direction: Vector3::new(0.0, 0.0, -1.0),
        };

        assert!(sphere.intersect(&ray, f32::INFINITY).is_none());
        assert!(!sphere.intersect_p(&ray, f32::INFINITY));
    }

    #[test]
    fn ray_hits_translated_sphere() {
        let sphere = Sphere::new(1.0, Transform::translate(Vector3::new(3.0, 0.0, 0.0)));
        let ray = Ray {
            origin: Point3::new(3.0, 0.0, 5.0),
            direction: Vector3::new(0.0, 0.0, -1.0),
        };

        let hit = sphere.intersect(&ray, f32::INFINITY).expect("should hit");
        assert_point_approx_eq(hit.intr.p, Point3::new(3.0, 0.0, 1.0));
        assert_normal_approx_eq(hit.intr.n, Normal3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn ray_starting_inside_sphere_uses_far_root() {
        // t0 (near root) is behind the ray origin here, so the only valid hit is
        // the far root t1 — exercises the t0-rejected/t1-accepted branch.
        let sphere = Sphere::new(2.0, Transform::IDENTITY);
        let ray = Ray {
            origin: Point3::ZERO,
            direction: Vector3::new(0.0, 0.0, 1.0),
        };

        let hit = sphere.intersect(&ray, f32::INFINITY).expect("should hit");
        assert!((hit.t_hit - 2.0).abs() < 1e-4);
        assert_point_approx_eq(hit.intr.p, Point3::new(0.0, 0.0, 2.0));
    }

    #[test]
    fn respects_t_max() {
        let sphere = Sphere::new(1.0, Transform::IDENTITY);
        let ray = Ray {
            origin: Point3::new(0.0, 0.0, 5.0),
            direction: Vector3::new(0.0, 0.0, -1.0),
        };

        // Hit is at t=4.0; t_max cuts it off before that.
        assert!(sphere.intersect(&ray, 3.0).is_none());
        assert!(!sphere.intersect_p(&ray, 3.0));
    }

    #[test]
    fn hit_point_lies_on_sphere_surface() {
        let sphere = Sphere::new(1.7, Transform::translate(Vector3::new(1.0, 2.0, 3.0)));
        let ray = Ray {
            origin: Point3::new(1.0, 2.0, 10.0),
            direction: Vector3::new(0.0, 0.0, -1.0),
        };

        let hit = sphere.intersect(&ray, f32::INFINITY).expect("should hit");
        let center = Point3::new(1.0, 2.0, 3.0);
        let dist_from_center = (hit.intr.p - center).0.length();
        assert!((dist_from_center - 1.7).abs() < 1e-4);
    }
}
