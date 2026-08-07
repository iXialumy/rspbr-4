//! Appendix B.6 — Parallelism, narrowed to the one primitive the CPU render
//! loop needs: `parallel_for_2d`, pbrt's `ParallelFor2D` tiling. A plain
//! generic function, not a macro — Rust closures already give the
//! caller-supplied-callback shape pbrt gets from a `std::function`.

use glam::IVec2;
use rayon::prelude::*;

/// A half-open range of pixels: `[x0, x1) x [y0, y1)`. pbrt's `Bounds2i`,
/// narrowed to just what tiling needs (no general set operations).
#[derive(Clone, Copy, Debug)]
pub struct TileBounds {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl TileBounds {
    /// Row-major iteration over every pixel in this tile — pbrt's `Bounds2i`
    /// range-for iteration order (`for (Point2i p : tileBounds)`).
    pub fn pixels(&self) -> impl Iterator<Item = IVec2> + '_ {
        (self.y0..self.y1)
            .flat_map(move |y| (self.x0..self.x1).map(move |x| IVec2::new(x as i32, y as i32)))
    }
}

/// pbrt's tile-size heuristic (`ParallelFor2D`, util/parallel.cpp): pick a
/// square tile so the image splits into roughly one tile per worker thread,
/// never smaller than 1 pixel.
fn tile_size(width: u32, height: u32, num_threads: usize) -> u32 {
    let area = width as f64 * height as f64;
    let threads = num_threads.max(1) as f64;
    ((area / threads).sqrt().floor() as u32).max(1)
}

/// pbrt's `ParallelFor2D`: splits `width x height` into tiles (see
/// `tile_size`) and runs `func` on each in parallel, collecting one result
/// per tile — tiles are disjoint, so no two calls ever touch the same
/// pixel. Returns `Vec<T>` (pbrt's is side-effecting) so callers can merge
/// each tile's results into a shared `Film` however they see fit.
pub fn parallel_for_2d<F, T>(width: u32, height: u32, func: F) -> Vec<T>
where
    F: Fn(TileBounds) -> T + Sync,
    T: Send,
{
    if width == 0 || height == 0 {
        return Vec::new();
    }

    let tile = tile_size(width, height, rayon::current_num_threads());
    let n_tiles_x = width.div_ceil(tile);
    let n_tiles_y = height.div_ceil(tile);

    (0..n_tiles_x * n_tiles_y)
        .into_par_iter()
        .map(|tile_index| {
            let tx = tile_index % n_tiles_x;
            let ty = tile_index / n_tiles_x;
            let x0 = tx * tile;
            let y0 = ty * tile;
            TileBounds {
                x0,
                y0,
                x1: (x0 + tile).min(width),
                y1: (y0 + tile).min(height),
            }
        })
        .map(&func)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_size_is_never_zero_even_for_tiny_images() {
        assert!(tile_size(1, 1, 16) >= 1);
        assert!(tile_size(0, 0, 16) >= 1);
    }

    #[test]
    fn tile_size_roughly_gives_one_tile_per_thread() {
        let size = tile_size(1000, 1000, 4);
        let n_tiles_x = 1000_u32.div_ceil(size);
        let n_tiles_y = 1000_u32.div_ceil(size);
        assert!(
            (n_tiles_x * n_tiles_y) >= 4,
            "expected at least one tile per thread, got {}",
            n_tiles_x * n_tiles_y
        );
    }

    #[test]
    fn empty_image_produces_no_tiles() {
        assert!(parallel_for_2d(0, 10, |_| ()).is_empty());
        assert!(parallel_for_2d(10, 0, |_| ()).is_empty());
    }

    #[test]
    fn tiles_partition_the_image_exactly() {
        let width = 37;
        let height = 23;
        let tiles = parallel_for_2d(width, height, |tile| tile.pixels().collect::<Vec<_>>());

        let mut seen = vec![false; (width * height) as usize];
        for pixels in tiles {
            for p in pixels {
                let idx = (p.y as u32 * width + p.x as u32) as usize;
                assert!(!seen[idx], "pixel {p:?} covered by more than one tile");
                seen[idx] = true;
            }
        }
        assert!(seen.into_iter().all(|s| s), "some pixel never covered by any tile");
    }

    #[test]
    fn single_pixel_image_is_one_tile() {
        let tiles = parallel_for_2d(1, 1, |tile| tile.pixels().collect::<Vec<_>>());
        assert_eq!(tiles.len(), 1);
        assert_eq!(tiles[0], vec![IVec2::new(0, 0)]);
    }
}
