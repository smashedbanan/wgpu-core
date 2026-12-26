# wgpu-core 30.0.2, patched for ExtractMeMaybe

The `wgpu-core` 30.0.1 package as published on crates.io (upstream
[gfx-rs/wgpu](https://github.com/gfx-rs/wgpu) commit `40f4a34ebaf56f9a046231f54125ad046239d3f3`,
path `wgpu-core`; see `.cargo_vcs_info.json`), with this README added, as the first commit, so that
a `[patch.crates-io]` entry takes its dependencies (`wgpu-hal`, `wgpu-types`, `naga`) from crates.io
as the published crate does. The commits after it are the changes, and one that brings the
package to 30.0.2 as published on crates.io (upstream tag `v30.0.2`; that package has no
`.cargo_vcs_info.json`), applied as the diff between the two published packages. Licensed as
upstream: MIT or Apache-2.0 (`LICENSE.MIT`, `LICENSE.APACHE`).

## Changes

- A bind group no longer records an init action for a texture binding whose range is already
  initialised when the group is made, if the texture's usage cannot lose that (no
  `RENDER_ATTACHMENT`, which `TRANSIENT_ATTACHMENT` needs too): only a render pass's discard of an
  attachment makes initialised texture memory uninitialised again. Every flush of a
  bind group walks its init actions (`flush_bindings_helper`), so a bindless material slab of
  hundreds of textures re-checked all of them at every rebind, each check finding nothing to do.
- A tracker's resource set drops and clears by its members alone. Its vectors are as long as the
  highest tracker index any resource of its kind has had, which never shrinks, so dropping a
  finished command buffer's trackers read every entry, for every command buffer, inside
  `Queue::submit`'s maintain; and a pooled usage scope, cleared and sized again for every pass,
  dropped every entry and wrote it again. Upstream: rowanG077's commit
  [46183d0](https://github.com/rowanG077/wgpu/commit/46183d0269bd98f6e0d6f4f27e490be58f89eeb6),
  offered in [gfx-rs/wgpu#10862](https://github.com/gfx-rs/wgpu/pull/10862) as a follow-up, does
  the same; nothing is merged yet.
- A pass that sets a bind group it has already set this pass no longer adds it to the command
  buffer's tracker again, nor, in a render pass, merges its resources into the pass's usage scope
  again (a compute pass merges per dispatch): the tracker only holds the group alive and the merge
  of the same uses changes nothing. wgpu drops a repeat of the group bound at the same slot at
  record time, so this acts on a group set again after another, at another slot, or with dynamic
  offsets, as a pass that returns to a bindless material slab between batches does. Upstream has
  nothing like it: [gfx-rs/wgpu#9632](https://github.com/gfx-rs/wgpu/pull/9632), which deduplicated
  the bind group tracker by pointer, was closed unmerged, wanting benchmarks.
- A free command encoder is reused only under the label it was last used under; wgpu hands out the
  last one freed, whatever it is for. On Vulkan an encoder keeps as many command buffers as its
  largest use needed, 80 KiB or more each on RADV, so as encoders swapped uses from frame to frame
  they all grew to the size of the largest: in ExtractMeMaybe up to 48 buffers each, 1.3 GiB in all
  on one map, where most uses need 3. Upstream has nothing like it:
  [gfx-rs/wgpu#10880](https://github.com/gfx-rs/wgpu/pull/10880) and
  [#11517](https://github.com/gfx-rs/wgpu/pull/11517), both open, free an encoder's idle command
  buffers in `wgpu-hal` instead. An app that makes up labels without end would keep an encoder for
  each.

## Tests

`cargo test --lib` runs the package's unit tests; `proptest`, which the backported
gfx-rs/wgpu#10002 test needs, is added as a dev-dependency here. The bind group tests in
`src/command/pass.rs` need a device, so they build only with `--features noop,wgsl`, which runs them
on the noop backend (`wgsl` because a device's indirect validation compiles a WGSL shader), as do
the test in `src/command/allocator.rs` and the test of gfx-rs/wgpu#10212's backport in
`src/track/texture.rs`, whose upstream test needs a GPU.

## Backports from upstream trunk

Upstream fixes from after 30.0.1 that change only `wgpu-core`'s source and none of its public API,
so `wgpu` 30.0.x and Bevy 0.20.1 build against them unchanged. Each commit keeps its upstream
author and names the trunk commit it came from; their CHANGELOG, test and Cargo.toml changes are
left out.

- gfx-rs/wgpu#9791: zero-initialise the padding at the end of a buffer allocation.
- gfx-rs/wgpu#9960: drop `PendingSubmission`'s guards in reverse acquisition order (a deadlock).
- gfx-rs/wgpu#10002: corner cases in initialised range tracking.
- gfx-rs/wgpu#9958: a spurious assertion in `Device::maintain` when threads race to poll.
- gfx-rs/wgpu#9959: `Buffer::unmap` failing with `NotMapped` when it races a `Buffer::map`.
- gfx-rs/wgpu#10301: pending buffer maps no longer succeed after the device is lost.
- gfx-rs/wgpu#10212: a pass's first use of a texture subresource the command buffer has not seen
  yet sets its start state, where the last use did, so the barrier at submit moved it into the
  layout of the pass's last use. Only a compute pass can use a subresource in more than one state
  (each dispatch is its own usage scope); a render pass's merge has one state for each.

`emm-30.0.1-3` also carried gfx-rs/wgpu#10188 (small bind group descriptors stored inline) and
gfx-rs/wgpu#10319 (one barrier for a batch of queue writes, recorded at submit). They are reverted
here: in ExtractMeMaybe's A/B neither gained measurable frame time on any map. The revert's commit
message also says Streets' submits and frames got slower; a second A/B session did not reproduce
that, and neither the eight nor the six changed frame time beyond the A/B's noise.
