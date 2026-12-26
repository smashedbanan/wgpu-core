use alloc::{boxed::Box, string::String, vec::Vec};

use crate::lock::{rank, Mutex};
use crate::FastHashMap;

/// A pool of free [`wgpu_hal::CommandEncoder`]s, owned by a `Device`.
///
/// Each encoder in this list is in the "closed" state.
///
/// Since a raw [`CommandEncoder`][ce] is itself a pool for allocating
/// raw [`CommandBuffer`][cb]s, this is a pool of pools.
///
/// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
/// [ce]: hal::CommandEncoder
/// [cb]: hal::Api::CommandBuffer
///
/// The free encoders are kept by the label they were last used under, and serve only that label
/// again. On Vulkan a raw encoder keeps as many command buffers as its largest use needed, each
/// with the driver's memory behind it. Handed to whichever use came next, every encoder in turn
/// grew to the size of the largest use of all.
///
/// shortcut: an encoder whose label never comes back is kept until the device is dropped, so an
/// app that makes up labels without end would leak them; drop the encoders of labels unused for
/// a while if one does.
pub(crate) struct CommandAllocator {
    free_encoders: Mutex<FastHashMap<String, Vec<Box<dyn hal::DynCommandEncoder>>>>,
}

impl CommandAllocator {
    pub(crate) fn new() -> Self {
        Self {
            free_encoders: Mutex::new(
                rank::COMMAND_ALLOCATOR_FREE_ENCODERS,
                FastHashMap::default(),
            ),
        }
    }

    /// Return a fresh [`wgpu_hal::CommandEncoder`] in the "closed" state.
    ///
    /// If the pool has a free encoder last used under `label`, take that.
    /// Otherwise, create a new one on `device`.
    ///
    /// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
    pub(crate) fn acquire_encoder(
        &self,
        device: &dyn hal::DynDevice,
        queue: &dyn hal::DynQueue,
        label: &str,
    ) -> Result<Box<dyn hal::DynCommandEncoder>, hal::DeviceError> {
        let mut free_encoders = self.free_encoders.lock();
        match free_encoders.get_mut(label).and_then(Vec::pop) {
            Some(encoder) => Ok(encoder),
            None => unsafe {
                let hal_desc = hal::CommandEncoderDescriptor { label: None, queue };
                device.create_command_encoder(&hal_desc)
            },
        }
    }

    /// Add `encoder`, last used under `label`, back to the free pool.
    pub(crate) fn release_encoder(&self, encoder: Box<dyn hal::DynCommandEncoder>, label: String) {
        let mut free_encoders = self.free_encoders.lock();
        free_encoders.entry(label).or_default().push(encoder);
    }
}

#[cfg(all(test, feature = "noop", feature = "wgsl"))]
mod tests {
    use crate::command::CommandEncoderStatus;
    use crate::global::Global;
    use crate::instance::RequestAdapterOptions;

    #[test]
    fn an_encoder_is_reused_only_for_its_own_label() {
        let mut desc = wgt::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgt::Backends::NOOP;
        desc.backend_options.noop.enable = true;
        let global = Global::new("test", desc, None);
        let adapter = global
            .request_adapter(&RequestAdapterOptions::default(), wgt::Backends::NOOP, None)
            .unwrap();
        let (device, _queue) = global
            .adapter_request_device(adapter, &Default::default(), None, None)
            .unwrap();
        let device = global.hub.devices.get(device);

        // The raw encoder a command encoder of this label gets; it is free again on return.
        let raw = |label: &str| {
            let encoder = device.create_command_encoder(&Some(label.into())).unwrap();
            let data = encoder.data.lock();
            let CommandEncoderStatus::Recording(data) = &*data else {
                panic!("a new encoder records");
            };
            (&raw const **data.encoder.raw).cast::<()>()
        };
        let (large, small) = (raw("large"), raw("small"));
        assert_ne!(small, large, "another label's free encoder is left alone");
        assert_eq!(raw("large"), large);
        assert_eq!(raw("small"), small);
    }
}
