//! Generic pass functions that both compute and render passes need.

use crate::binding_model::{BindError, BindGroup, ImmediateUploadError};
use crate::command::encoder::EncodingState;
use crate::command::{
    bind::Binder, memory_init::SurfacesInDiscardState, query::QueryResetMap, DebugGroupError,
    QueryUseError,
};
use crate::device::{Device, DeviceError, MissingFeatures};
use crate::pipeline::LateSizedBufferGroup;
use crate::resource::{DestroyedResourceError, Labeled, ParentDevice, QuerySet, Trackable};
use crate::track::{ResourceUsageCompatibilityError, TrackerIndex, UsageScope};
use crate::{api_log, binding_model, FastHashSet};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::str;
use thiserror::Error;
use wgt::error::{ErrorType, WebGpuError};
use wgt::DynamicOffset;

#[derive(Clone, Debug, Error)]
#[error(
    "Bind group index {index} is greater than the device's configured `max_bind_groups` limit {max}"
)]
pub struct BindGroupIndexOutOfRange {
    pub index: u32,
    pub max: u32,
}

#[derive(Clone, Debug, Error)]
#[error("Pipeline must be set")]
pub struct MissingPipeline;

#[derive(Clone, Debug, Error)]
#[error("Setting `values_offset` to be `None` is only for internal use in render bundles")]
pub struct InvalidValuesOffset;

impl WebGpuError for InvalidValuesOffset {
    fn webgpu_error_type(&self) -> ErrorType {
        ErrorType::Validation
    }
}

pub(crate) struct PassState<'scope, 'snatch_guard, 'cmd_enc> {
    pub(crate) base: EncodingState<'snatch_guard, 'cmd_enc>,

    /// Immediate texture inits required because of prior discards. Need to
    /// be inserted before texture reads.
    pub(crate) pending_discard_init_fixups: SurfacesInDiscardState,

    pub(crate) scope: UsageScope<'scope>,

    pub(crate) binder: Binder,

    pub(crate) temp_offsets: Vec<u32>,

    /// The bind groups set so far in this pass, by tracker index.
    pub(crate) bound_bind_groups: FastHashSet<TrackerIndex>,

    pub(crate) dynamic_offset_count: usize,

    pub(crate) string_offset: usize,
}

pub(crate) fn set_bind_group<E>(
    state: &mut PassState,
    device: &Arc<Device>,
    dynamic_offsets: &[DynamicOffset],
    index: u32,
    num_dynamic_offsets: usize,
    bind_group: Option<Arc<BindGroup>>,
    merge_bind_groups: bool,
) -> Result<(), E>
where
    E: From<DeviceError>
        + From<BindGroupIndexOutOfRange>
        + From<ResourceUsageCompatibilityError>
        + From<DestroyedResourceError>
        + From<BindError>,
{
    if let Some(ref bind_group) = bind_group {
        api_log!("Pass::set_bind_group {index} {}", bind_group.error_ident());
    } else {
        api_log!("Pass::set_bind_group {index} None");
    }

    let max_bind_groups = state.base.device.limits.max_bind_groups;
    if index >= max_bind_groups {
        return Err(BindGroupIndexOutOfRange {
            index,
            max: max_bind_groups,
        }
        .into());
    }

    state.temp_offsets.clear();
    state.temp_offsets.extend_from_slice(
        &dynamic_offsets
            [state.dynamic_offset_count..state.dynamic_offset_count + num_dynamic_offsets],
    );
    state.dynamic_offset_count += num_dynamic_offsets;

    if let Some(bind_group) = bind_group {
        // A bind group set again in this pass is in the tracker already and, in a render pass, its
        // resources in the usage scope, where merging the same uses again changes nothing. A
        // repeat at the same slot never gets here; a pass that returns to a bindless material
        // slab, of hundreds of textures, between batches does.
        let first = state.bound_bind_groups.insert(bind_group.tracker_index());

        // Add the bind group to the tracker. This is done for both compute and
        // render passes, and is used to fail submission of the command buffer if
        // any resource in any of the bind groups has been destroyed, whether or
        // not the bind group is actually used by the pipeline.
        let bind_group = if first {
            state.base.tracker.bind_groups.insert_single(bind_group)
        } else {
            &bind_group
        };

        bind_group.same_device(device)?;

        bind_group.validate_dynamic_bindings(index, &state.temp_offsets)?;

        if merge_bind_groups && first {
            // Merge the bind group's resources into the tracker. We only do this
            // for render passes. For compute passes it is done per dispatch in
            // [`flush_bindings`].
            unsafe {
                state.scope.merge_bind_group(&bind_group.used)?;
            }
        }
        //Note: stateless trackers are not merged: the lifetime reference
        // is held to the bind group itself.

        state
            .binder
            .assign_group(index as usize, bind_group, &state.temp_offsets);
    } else {
        if !state.temp_offsets.is_empty() {
            return Err(BindError::DynamicOffsetCountNotZero {
                group: index,
                actual: state.temp_offsets.len(),
            }
            .into());
        }

        state.binder.clear_group(index as usize);
    };

    Ok(())
}

/// Implementation of `flush_bindings` for both compute and render passes.
///
/// See the compute pass version of `State::flush_bindings` for an explanation
/// of some differences in handling the two types of passes.
pub(super) fn flush_bindings_helper(state: &mut PassState) -> Result<(), DestroyedResourceError> {
    let start = state.binder.take_rebind_start_index();
    let entries = state.binder.list_valid_with_start(start);
    let pipeline_layout = state.binder.pipeline_layout.as_ref().unwrap();

    for (i, bind_group, dynamic_offsets) in entries {
        state.base.buffer_memory_init_actions.extend(
            bind_group.buffer_init_actions.iter().filter_map(|action| {
                action
                    .buffer
                    .initialization_status
                    .read()
                    .check_action(action)
            }),
        );
        for action in bind_group.texture_init_actions.iter() {
            state.pending_discard_init_fixups.extend(
                state
                    .base
                    .texture_memory_actions
                    .register_init_action(action),
            );
        }

        let used_resource = bind_group
            .used
            .acceleration_structures
            .into_iter()
            .map(|tlas| crate::ray_tracing::AsAction::UseTlas(tlas.clone()));

        state.base.as_actions.extend(used_resource);

        let raw_bg = bind_group.try_raw(state.base.snatch_guard)?;
        unsafe {
            state.base.raw_encoder.set_bind_group(
                pipeline_layout
                    .raw()
                    .expect("Pipeline layout should be valid at this point"),
                i as u32,
                raw_bg,
                dynamic_offsets,
            );
        }
    }

    Ok(())
}

pub(super) fn change_pipeline_layout<E, F: FnOnce()>(
    state: &mut PassState,
    pipeline_layout: &Arc<binding_model::PipelineLayout>,
    late_sized_buffer_groups: &[LateSizedBufferGroup],
    f: F,
) -> Result<(), E>
where
    E: From<DestroyedResourceError>,
{
    if state
        .binder
        .change_pipeline_layout(pipeline_layout, late_sized_buffer_groups)
    {
        f();

        super::immediates_clear(
            0,
            pipeline_layout.immediate_size,
            |clear_offset, clear_data| unsafe {
                state.base.raw_encoder.set_immediates(
                    pipeline_layout
                        .raw()
                        .expect("Pipeline layout should be valid at this point"),
                    clear_offset,
                    clear_data,
                );
            },
        );
    }
    Ok(())
}

pub(crate) fn validate_immediates_alignment(
    offset: u32,
    size_bytes: u32,
) -> Result<(), ImmediateUploadError> {
    if !offset.is_multiple_of(wgt::IMMEDIATE_DATA_ALIGNMENT) {
        return Err(ImmediateUploadError::StartOffsetUnaligned(offset));
    }

    if !size_bytes.is_multiple_of(wgt::IMMEDIATE_DATA_ALIGNMENT) {
        return Err(ImmediateUploadError::SizeUnaligned(size_bytes));
    }

    Ok(())
}

pub(crate) fn set_immediates<E, F: FnOnce(&[u32])>(
    state: &mut PassState,
    immediates_data: &[u32],
    offset: u32,
    size_bytes: u32,
    values_offset: Option<u32>,
    f: F,
) -> Result<(), E>
where
    E: From<ImmediateUploadError> + From<InvalidValuesOffset> + From<MissingPipeline>,
{
    api_log!("Pass::set_immediates");

    // Alignment has been validated by `validate_immediates_alignment` when pushing `SetImmediate` commands.

    let values_offset = values_offset.ok_or(InvalidValuesOffset)?;

    let pipeline_layout = state
        .binder
        .pipeline_layout
        .as_ref()
        .ok_or(MissingPipeline)?;

    pipeline_layout.validate_immediates_ranges(offset, size_bytes)?;

    let values_offset_usize = usize::try_from(values_offset)
        .expect("`values_offset` is outside the bounds of `usize` (!?)");
    if values_offset_usize > immediates_data.len() {
        panic!(
            "Internal error: `set_immediates` values offset ({}) \
            overruns the immediates data length ({})",
            values_offset,
            immediates_data.len()
        );
    }

    let size_immediate_elements = size_bytes / wgt::IMMEDIATE_DATA_ALIGNMENT;
    let size_immediate_elements_usize = usize::try_from(size_immediate_elements)
        .expect("`size_immediate_elements` is outside the bounds of `usize` (!?)");
    if size_immediate_elements_usize > immediates_data.len() - values_offset_usize {
        panic!(
            "Internal error: `set_immediates` values offset + count ({} + {}) \
            overruns the immediates data length ({})",
            values_offset,
            size_immediate_elements,
            immediates_data.len()
        );
    }

    // NOTE: These additions are will not overflow, because we've validated the range above.
    let values_end_offset = values_offset_usize + size_immediate_elements_usize;
    let data_slice = &immediates_data[(values_offset_usize)..values_end_offset];

    f(data_slice);

    unsafe {
        state.base.raw_encoder.set_immediates(
            pipeline_layout
                .raw()
                .expect("Pipeline layout should be valid at this point"),
            offset,
            data_slice,
        )
    }
    Ok(())
}

pub(crate) fn write_timestamp<E>(
    state: &mut PassState,
    device: &Arc<Device>,
    pending_query_resets: Option<&mut QueryResetMap>,
    query_set: Arc<QuerySet>,
    query_index: u32,
) -> Result<(), E>
where
    E: From<MissingFeatures> + From<QueryUseError> + From<DeviceError>,
{
    api_log!(
        "Pass::write_timestamps {query_index} {}",
        query_set.error_ident()
    );

    query_set.same_device(device)?;

    state
        .base
        .device
        .require_features(wgt::Features::TIMESTAMP_QUERY_INSIDE_PASSES)?;

    let query_set = state.base.tracker.query_sets.insert_single(query_set);

    query_set.validate_and_write_timestamp(
        state.base.raw_encoder,
        query_index,
        pending_query_resets,
        state.base.snatch_guard,
        state.base.query_set_writes,
    )?;
    Ok(())
}

pub(crate) fn push_debug_group(state: &mut PassState, string_data: &[u8], len: usize) {
    *state.base.debug_scope_depth += 1;
    if !state
        .base
        .device
        .instance_flags
        .contains(wgt::InstanceFlags::DISCARD_HAL_LABELS)
    {
        let label =
            str::from_utf8(&string_data[state.string_offset..state.string_offset + len]).unwrap();

        api_log!("Pass::push_debug_group {label:?}");
        unsafe {
            state.base.raw_encoder.begin_debug_marker(label);
        }
    }
    state.string_offset += len;
}

pub(crate) fn pop_debug_group<E>(state: &mut PassState) -> Result<(), E>
where
    E: From<DebugGroupError>,
{
    api_log!("Pass::pop_debug_group");

    if *state.base.debug_scope_depth == 0 {
        return Err(DebugGroupError::InvalidPop.into());
    }
    *state.base.debug_scope_depth -= 1;
    if !state
        .base
        .device
        .instance_flags
        .contains(wgt::InstanceFlags::DISCARD_HAL_LABELS)
    {
        unsafe {
            state.base.raw_encoder.end_debug_marker();
        }
    }
    Ok(())
}

pub(crate) fn insert_debug_marker(state: &mut PassState, string_data: &[u8], len: usize) {
    if !state
        .base
        .device
        .instance_flags
        .contains(wgt::InstanceFlags::DISCARD_HAL_LABELS)
    {
        let label =
            str::from_utf8(&string_data[state.string_offset..state.string_offset + len]).unwrap();
        api_log!("Pass::insert_debug_marker {label:?}");
        unsafe {
            state.base.raw_encoder.insert_debug_marker(label);
        }
    }
    state.string_offset += len;
}

#[cfg(all(test, feature = "noop", feature = "wgsl"))]
mod tests {
    use alloc::{vec, vec::Vec};

    use crate::binding_model::{
        BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor, BindingResource,
        BufferBinding,
    };
    use crate::command::{
        CommandEncoderError, CommandEncoderStatus, ComputePassDescriptor,
        RenderPassColorAttachment, RenderPassDescriptor, RenderPassError, RenderPassErrorInner,
    };
    use crate::device::queue::QueueSubmitError;
    use crate::global::Global;
    use crate::id::{BindGroupId, BufferId, CommandEncoderId, DeviceId, QueueId, TextureViewId};
    use crate::instance::RequestAdapterOptions;

    fn device() -> (Global, DeviceId, QueueId) {
        let mut desc = wgt::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgt::Backends::NOOP;
        desc.backend_options.noop.enable = true;
        let global = Global::new("test", desc, None);
        let adapter = global
            .request_adapter(&RequestAdapterOptions::default(), wgt::Backends::NOOP, None)
            .unwrap();
        let (device, queue) = global
            .adapter_request_device(adapter, &Default::default(), None, None)
            .unwrap();
        (global, device, queue)
    }

    /// A bind group of a layout of its own, with one binding.
    fn group(
        global: &Global,
        device: DeviceId,
        ty: wgt::BindingType,
        resource: BindingResource,
    ) -> BindGroupId {
        let entry = wgt::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgt::ShaderStages::COMPUTE | wgt::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let desc = BindGroupLayoutDescriptor {
            label: None,
            entries: vec![entry].into(),
        };
        let (layout, err) = global.device_create_bind_group_layout(device, &desc, None);
        assert!(err.is_none());
        let desc = BindGroupDescriptor {
            label: None,
            layout,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource,
            }]
            .into(),
        };
        let (group, err) = global.device_create_bind_group(device, &desc, None);
        assert!(err.is_none());
        group
    }

    /// A bind group over a uniform buffer of its own.
    fn buffer_group(global: &Global, device: DeviceId) -> (BufferId, BindGroupId) {
        let desc = wgt::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgt::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        };
        let (buffer, err) = global.device_create_buffer(device, &desc, None);
        assert!(err.is_none());
        let ty = wgt::BindingType::Buffer {
            ty: wgt::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let binding = BufferBinding {
            buffer,
            offset: 0,
            size: None,
        };
        (
            buffer,
            group(global, device, ty, BindingResource::Buffer(binding)),
        )
    }

    /// A view of a texture of its own.
    fn view(global: &Global, device: DeviceId, usage: wgt::TextureUsages) -> TextureViewId {
        let desc = wgt::TextureDescriptor {
            label: None,
            size: wgt::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgt::TextureDimension::D2,
            format: wgt::TextureFormat::Rgba8Unorm,
            usage,
            view_formats: Vec::new(),
        };
        let (texture, err) = global.device_create_texture(device, &desc, None);
        assert!(err.is_none());
        let (view, err) = global.texture_create_view(texture, &Default::default(), None);
        assert!(err.is_none());
        view
    }

    /// Records a compute pass that sets `groups` at slot 0 in turn.
    fn compute_pass(global: &Global, encoder: CommandEncoderId, groups: &[BindGroupId]) {
        let desc = ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        };
        let (mut pass, err) = global.command_encoder_begin_compute_pass(encoder, &desc);
        assert!(err.is_none());
        for &group in groups {
            global
                .compute_pass_set_bind_group(&mut pass, 0, Some(group), &[])
                .unwrap();
        }
        global.compute_pass_end(&mut pass).unwrap();
    }

    // A group's first set in a pass is tracked: submit must still see a buffer destroyed under it.
    #[test]
    fn submit_fails_on_a_group_set_again() {
        let (global, device, queue) = device();
        let (_, a) = buffer_group(&global, device);
        let (b_buffer, b) = buffer_group(&global, device);
        let (encoder, _) = global.device_create_command_encoder(device, &Default::default(), None);
        compute_pass(&global, encoder, &[a, b, a, b]);
        let (cmd_buf, err) = global.command_encoder_finish(encoder, &Default::default(), None);
        assert!(err.is_none());
        global.buffer_destroy(b_buffer);
        assert!(matches!(
            global.queue_submit(queue, &[cmd_buf]),
            Err((_, QueueSubmitError::DestroyedResource(_)))
        ));
    }

    // Each render pass is its own usage scope: a group set in an earlier pass is merged again.
    #[test]
    fn render_pass_merges_a_group_set_in_an_earlier_pass() {
        let (global, device, _) = device();
        let other = view(&global, device, wgt::TextureUsages::RENDER_ATTACHMENT);
        let usage = wgt::TextureUsages::RENDER_ATTACHMENT | wgt::TextureUsages::TEXTURE_BINDING;
        let sampled = view(&global, device, usage);
        let ty = wgt::BindingType::Texture {
            sample_type: wgt::TextureSampleType::Float { filterable: true },
            view_dimension: wgt::TextureViewDimension::D2,
            multisampled: false,
        };
        let g = group(&global, device, ty, BindingResource::TextureView(sampled));
        let (encoder, _) = global.device_create_command_encoder(device, &Default::default(), None);
        for target in [other, sampled] {
            let attachment = RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                load_op: wgt::LoadOp::Load,
                store_op: wgt::StoreOp::Store,
            };
            let desc = RenderPassDescriptor {
                color_attachments: vec![Some(attachment)].into(),
                ..Default::default()
            };
            let (mut pass, err) = global.command_encoder_begin_render_pass(encoder, &desc);
            assert!(err.is_none());
            global
                .render_pass_set_bind_group(&mut pass, 0, Some(g), &[])
                .unwrap();
            global.render_pass_end(&mut pass).unwrap();
        }
        let (_, err) = global.command_encoder_finish(encoder, &Default::default(), None);
        assert!(matches!(
            err,
            Some((
                _,
                CommandEncoderError::RenderPass(RenderPassError {
                    inner: RenderPassErrorInner::ResourceUsageCompatibility(_),
                    ..
                })
            ))
        ));
    }

    // Sets after a group's first in a pass track nothing, and a later pass tracks it again, once.
    // The groups alternate: a repeat at the same slot is dropped before it reaches the pass.
    #[test]
    fn each_pass_tracks_a_group_once() {
        let (global, device, _) = device();
        let (_, a) = buffer_group(&global, device);
        let (_, b) = buffer_group(&global, device);
        let (encoder, _) = global.device_create_command_encoder(device, &Default::default(), None);
        compute_pass(&global, encoder, &[a, b, a, b, a]);
        compute_pass(&global, encoder, &[a, b, a, b, a]);
        let (cmd_buf, err) = global.command_encoder_finish(encoder, &Default::default(), None);
        assert!(err.is_none());
        let tracked = match &*global.hub.command_buffers.get(cmd_buf).data.lock() {
            CommandEncoderStatus::Finished(data) => {
                (&data.trackers.bind_groups).into_iter().count()
            }
            _ => unreachable!(),
        };
        assert_eq!(tracked, 4);
    }
}
