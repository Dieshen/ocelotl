//! Workgroup counts that fit the device.
//!
//! One axis of a dispatch takes 65,535 workgroups on WebGPU, and on Vulkan
//! through it. CubeCL reports a larger count by panicking on a thread of its own,
//! so the launch returns, the output is never written and the caller hears
//! nothing. A count that depends on the input goes through here first.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::{Client, cubecl_err};

/// What one axis takes on every device: the WebGPU limit.
#[cfg(feature = "_gpu")]
const AXIS: u32 = 65_535;

/// `count` workgroups, wrapped onto a second axis where one is not enough. That
/// can start more than `count`, so it is only for a kernel that takes its place
/// from `ABSOLUTE_POS` and stops at the end of its work.
#[cfg(feature = "_gpu")]
pub(super) fn wrapped(op: &str, count: usize) -> Result<CubeCount> {
    let too_many = || cubecl_err(format!("{op}: {count} workgroups do not fit one dispatch"));
    let groups = u32::try_from(count.max(1)).map_err(|_| too_many())?;
    let x = groups.min(AXIS);
    let y = groups.div_ceil(x);
    if y > AXIS {
        return Err(too_many());
    }
    Ok(CubeCount::Static(x, y, 1))
}

/// A grid of workgroups for a kernel that takes its place from `CUBE_POS_X`, `_Y`
/// or `_Z`, and so cannot be wrapped: an error where the device has no room.
pub(super) fn grid(client: &Client, op: &str, groups: [usize; 3]) -> Result<CubeCount> {
    grid_within(client.properties().hardware.max_cube_count, op, groups)
}

fn grid_within(max: (u32, u32, u32), op: &str, groups: [usize; 3]) -> Result<CubeCount> {
    let axis = |count: usize, max: u32| u32::try_from(count).ok().filter(|n| *n <= max);
    match (
        axis(groups[0], max.0),
        axis(groups[1], max.1),
        axis(groups[2], max.2),
    ) {
        (Some(x), Some(y), Some(z)) => Ok(CubeCount::Static(x, y, z)),
        _ => Err(cubecl_err(format!(
            "{op}: a grid of {groups:?} workgroups does not fit this device's {max:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axes(count: CubeCount) -> (u32, u32, u32) {
        match count {
            CubeCount::Static(x, y, z) => (x, y, z),
            CubeCount::Dynamic(_) => panic!("a static count"),
        }
    }

    #[cfg(feature = "_gpu")]
    #[test]
    fn a_count_wraps_only_past_one_axis_and_covers_all_of_it() {
        let wrap = |count| axes(wrapped("op", count).unwrap());
        assert_eq!(wrap(0), (1, 1, 1));
        assert_eq!(wrap(65_535), (65_535, 1, 1));
        assert_eq!(wrap(65_536), (65_535, 2, 1));
        // Parakeet's first convolution on 121 s of audio.
        assert_eq!(wrap(387_264), (65_535, 6, 1));
        assert_eq!(wrap(65_535 * 65_535), (65_535, 65_535, 1));
        for count in [65_535 * 65_535 + 1, u32::MAX as usize + 1] {
            let error = wrapped("op", count).unwrap_err().to_string();
            assert!(error.contains("op") && error.contains(&count.to_string()));
        }
    }

    #[test]
    fn a_grid_past_any_axis_is_an_error() {
        let max = (9, 5, 3);
        assert_eq!(axes(grid_within(max, "op", [9, 5, 3]).unwrap()), max);
        for groups in [
            [10, 1, 1],
            [1, 6, 1],
            [1, 1, 4],
            [u32::MAX as usize + 2, 1, 1],
        ] {
            let error = grid_within(max, "op", groups).unwrap_err().to_string();
            assert!(error.contains("op") && error.contains(&groups[0].to_string()));
        }
    }
}
