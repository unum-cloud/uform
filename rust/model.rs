//! The model lifecycle: load an encoder into RAM or VRAM, describe it, and free it.
//!
//! Residency is in the constructor's name: [`Model::load_ram`] copies a checkpoint into host memory
//! and [`Model::load_vram`] onto devices, each with a `_buffer` twin reading the checkpoint from
//! memory. Quantization is the runtime [`DType`] passed at load, as in C, so a model has no type
//! parameter. One model serves every modality it was trained on.
//!
//! Every verb comes from [`ModelVerbs`] and [`EncodeVerbs`](crate::EncodeVerbs), written once over
//! the receiver: a [`Model`] runs on the calling thread, `model.on(&executor)` blocks on an
//! executor, and `model.deferred(&executor)` answers a [`Deferred`](crate::Deferred) from the same
//! verbs given owned arguments.
//!
//! File: rust/model.rs
//! Author: Ash Vardanian
//! Date: October 18, 2026

// The C mirror keeps the C spelling of every name.
#![allow(non_camel_case_types)]

use core::ffi::c_void;
use core::marker::PhantomData;
use core::ops::Deref;
use core::ptr;
use std::path::Path;

use crate::types::{
    Blocking, CPUClass, Calling, Completion, DType, Deferring, Executor, GPUClass, Handles, On, Progress, Result,
    Status, check, fail, lower_progress, path_view, ram_options, uform_bytes_view_t, uform_completion_blocking_k,
    uform_completion_t, uform_cpu_class_t, uform_dtype_t, uform_executor_t, uform_gpu_class_t, uform_outcome_t,
    uform_progress_t, uform_ram_options_t, uform_vram_options_t, vram_options,
};

// region: Raw Declarations

pub type uform_model_t = *mut c_void;

#[repr(C)]
pub struct uform_model_load_ram_t {
    pub model: *mut uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub path: uform_bytes_view_t,
    pub ram: uform_ram_options_t,
    pub cpu_class_ceiling: uform_cpu_class_t,
    pub quantization: uform_dtype_t,
    pub progress: uform_progress_t,
}

#[repr(C)]
pub struct uform_model_load_ram_buffer_t {
    pub model: *mut uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub buffer: uform_bytes_view_t,
    pub ram: uform_ram_options_t,
    pub cpu_class_ceiling: uform_cpu_class_t,
    pub quantization: uform_dtype_t,
    pub progress: uform_progress_t,
}

#[repr(C)]
pub struct uform_model_load_vram_t {
    pub model: *mut uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub path: uform_bytes_view_t,
    pub vram: uform_vram_options_t,
    pub gpu_class_ceiling: uform_gpu_class_t,
    pub quantization: uform_dtype_t,
    pub progress: uform_progress_t,
}

#[repr(C)]
pub struct uform_model_load_vram_buffer_t {
    pub model: *mut uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub buffer: uform_bytes_view_t,
    pub vram: uform_vram_options_t,
    pub gpu_class_ceiling: uform_gpu_class_t,
    pub quantization: uform_dtype_t,
    pub progress: uform_progress_t,
}

#[repr(C)]
#[derive(Default)]
pub struct uform_model_description_t {
    pub dimensions: usize,
    pub context: usize,
    pub quantization: uform_dtype_t,
    pub memory_usage: usize,
    pub cpu_class: uform_cpu_class_t,
    pub gpu_class: uform_gpu_class_t,
    pub token_width: usize,
    pub choice_temperature_groups: usize,
}

#[repr(C)]
pub struct uform_model_describe_t {
    pub model: uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub description: *mut uform_model_description_t,
}

unsafe extern "C" {
    pub fn uform_model_load_ram(arguments: *mut uform_model_load_ram_t);
    pub fn uform_model_load_ram_buffer(arguments: *mut uform_model_load_ram_buffer_t);
    pub fn uform_model_load_vram(arguments: *mut uform_model_load_vram_t);
    pub fn uform_model_load_vram_buffer(arguments: *mut uform_model_load_vram_buffer_t);
    pub fn uform_model_describe(arguments: *mut uform_model_describe_t);
    pub fn uform_model_free(model: uform_model_t);
}

// endregion: Raw Declarations

// region: Configs

/// What a loaded model reports about itself.
///
/// Mirrors `uform_model_description_t`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[non_exhaustive]
pub struct ModelDescription {
    /// Scalars per embedding row; Matryoshka prefixes of it are embeddings too.
    pub dimensions: usize,
    /// Tokens one item may span before it is truncated: bytes of text, patches of an image, tubes
    /// of a clip, frames of a recording.
    pub context: usize,
    /// The dtype the transformer blocks run in.
    pub quantization: DType,
    /// Bytes the model holds; activations are the executor's.
    pub memory_usage: usize,
    /// The class a RAM model's tower was packed for; `None` for a VRAM model.
    pub cpu_class: Option<CPUClass>,
    /// The class every replica of a VRAM model runs as; `None` for a RAM model.
    pub gpu_class: Option<GPUClass>,
    /// Scalars per token vector; zero when the checkpoint has no token head.
    pub token_width: usize,
    /// Question types the choice temperatures were calibrated over: zero without the byte decoder,
    /// one when uncalibrated.
    pub choice_temperature_groups: usize,
}

/// A checkpoint path and how it is copied into a new model in host memory; see [`Model::load_ram`].
///
/// Mirrors `uform_model_load_ram_t`.
pub struct ModelLoadRAMConfig<'config> {
    /// A safetensors checkpoint, read in full and closed before the load completes.
    pub path: &'config Path,
    /// The executor the load runs on; `None` loads on the calling thread.
    pub executor: Option<&'config Executor>,
    /// NUMA node IDs to place a replica of the block weights on apiece; empty places a single one
    /// where the load allocates.
    pub memory_domains: &'config [i32],
    /// The newest class to pack and dispatch as: the load runs the newest compiled class this CPU
    /// runs at or under it, and `None` sets no ceiling.
    pub cpu_class_ceiling: Option<CPUClass>,
    /// The dtype the transformer blocks run in: [`DType::BF16`] as the checkpoint stores it, or
    /// [`DType::E4M3`] quantized at load.
    pub quantization: DType,
    /// Reports the one model placed, once, and stops there if it says to; a stopped load creates no
    /// model.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config, Location: AsRef<Path> + ?Sized> From<&'config Location> for ModelLoadRAMConfig<'config> {
    fn from(path: &'config Location) -> Self {
        ModelLoadRAMConfig {
            path: path.as_ref(),
            executor: None,
            memory_domains: &[],
            cpu_class_ceiling: None,
            quantization: DType::BF16,
            progress: None,
            progress_steps: 0,
        }
    }
}

/// A checkpoint path and how it is copied onto devices; see [`Model::load_vram`].
///
/// Mirrors `uform_model_load_vram_t` beside its devices.
pub struct ModelLoadVRAMConfig<'config> {
    /// A safetensors checkpoint, read in full and closed before the load completes.
    pub path: &'config Path,
    /// The executor the upload runs on, one stream per device; `None` uploads on
    /// each device's null legacy stream.
    pub executor: Option<&'config Executor>,
    /// The newest class every device dispatches as; `None` sets no ceiling.
    pub gpu_class_ceiling: Option<GPUClass>,
    /// The dtype the transformer blocks run in, as for [`ModelLoadRAMConfig::quantization`].
    pub quantization: DType,
    /// Reports the GPUs loaded and stops wherever it says to; a stopped load creates no model.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config, Location: AsRef<Path> + ?Sized> From<&'config Location> for ModelLoadVRAMConfig<'config> {
    fn from(path: &'config Location) -> Self {
        ModelLoadVRAMConfig {
            path: path.as_ref(),
            executor: None,
            gpu_class_ceiling: None,
            quantization: DType::BF16,
            progress: None,
            progress_steps: 0,
        }
    }
}

/// A checkpoint held in memory and how it is copied into a new model in host memory; see
/// [`Model::load_ram_buffer`].
///
/// Mirrors `uform_model_load_ram_buffer_t`.
pub struct ModelLoadRAMBufferConfig<'config> {
    /// The safetensors checkpoint itself, copied before the load completes.
    pub buffer: &'config [u8],
    /// The executor the load runs on; `None` loads on the calling thread.
    pub executor: Option<&'config Executor>,
    /// NUMA node IDs to place a replica of the block weights on apiece; empty places a single one
    /// where the load allocates.
    pub memory_domains: &'config [i32],
    /// The newest class to pack and dispatch as, as for [`ModelLoadRAMConfig::cpu_class_ceiling`].
    pub cpu_class_ceiling: Option<CPUClass>,
    /// The dtype the transformer blocks run in, as for [`ModelLoadRAMConfig::quantization`].
    pub quantization: DType,
    /// Reports the one model placed, once, and stops there if it says to; a stopped load creates no
    /// model.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config> From<&'config [u8]> for ModelLoadRAMBufferConfig<'config> {
    fn from(buffer: &'config [u8]) -> Self {
        ModelLoadRAMBufferConfig {
            buffer,
            executor: None,
            memory_domains: &[],
            cpu_class_ceiling: None,
            quantization: DType::BF16,
            progress: None,
            progress_steps: 0,
        }
    }
}

impl<'config, Bytes: Deref<Target = [u8]>> From<&'config Bytes> for ModelLoadRAMBufferConfig<'config> {
    fn from(bytes: &'config Bytes) -> Self {
        ModelLoadRAMBufferConfig::from(&**bytes)
    }
}

/// A checkpoint held in memory and how it is copied onto devices; see [`Model::load_vram_buffer`].
///
/// Mirrors `uform_model_load_vram_buffer_t` beside its devices.
pub struct ModelLoadVRAMBufferConfig<'config> {
    /// The safetensors checkpoint itself, in host or device memory, copied before
    /// the load completes.
    pub buffer: &'config [u8],
    /// The executor the upload runs on, one stream per device; `None` uploads on
    /// each device's null legacy stream.
    pub executor: Option<&'config Executor>,
    /// The newest class every device dispatches as, as for
    /// [`ModelLoadVRAMConfig::gpu_class_ceiling`].
    pub gpu_class_ceiling: Option<GPUClass>,
    /// The dtype the transformer blocks run in, as for [`ModelLoadRAMConfig::quantization`].
    pub quantization: DType,
    /// Reports the GPUs loaded and stops wherever it says to; a stopped load creates no model.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config> From<&'config [u8]> for ModelLoadVRAMBufferConfig<'config> {
    fn from(buffer: &'config [u8]) -> Self {
        ModelLoadVRAMBufferConfig {
            buffer,
            executor: None,
            gpu_class_ceiling: None,
            quantization: DType::BF16,
            progress: None,
            progress_steps: 0,
        }
    }
}

impl<'config, Bytes: Deref<Target = [u8]>> From<&'config Bytes> for ModelLoadVRAMBufferConfig<'config> {
    fn from(bytes: &'config Bytes) -> Self {
        ModelLoadVRAMBufferConfig::from(&**bytes)
    }
}

// endregion: Configs

// region: Model

/// A loaded encoder: its weights, their packed copies, and on a GPU the session its attention runs
/// on, whose verbs come from [`ModelVerbs`] and [`EncodeVerbs`](crate::EncodeVerbs).
///
/// ```no_run
/// use uform::*;
///
/// let model = Model::load_ram("model.safetensors")?;
/// let executor = Executor::for_ram(ExecutorForRAMConfig::default())?;
/// let mut arena = Arena::new_in(&executor, Residency::RAM)?;
/// let encoded = model.on(&executor).text_encode(&["a caption"], Outputs::EMBEDDINGS, DType::F32, &mut arena)?;
/// if let Some(embeddings) = encoded.embeddings {
///     println!("{} rows of {}", embeddings.count(), embeddings.columns());
/// }
/// # Ok::<(), uform::Error>(())
/// ```
///
/// Mirrors `uform_model_t`; dropping it calls `uform_model_free`.
#[derive(Debug)]
pub struct Model {
    pub(crate) handle: uform_model_t,
}

// Safety: the library shares a model across executors, whose calls take turns on its session.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { uform_model_free(self.handle) }
    }
}

impl Model {
    /// A model whose handle a constructor is about to fill.
    fn null() -> Self {
        Model { handle: ptr::null_mut() }
    }

    /// The receiver whose verbs block on `executor`, failing `Contended` while another holds it.
    ///
    /// Rust-only.
    pub fn on<'model>(&'model self, executor: &'model Executor) -> On<'model, Model> {
        On { handle: self, executor, completion: PhantomData }
    }

    /// The receiver whose verbs submit their calls to `executor`, answering a
    /// [`Deferred`](crate::Deferred) from the same verbs given owned arguments.
    ///
    /// The library reads a deferred call's inputs after the verb returns, so passing
    /// texts by reference does not compile:
    ///
    /// ```compile_fail,E0277
    /// use uform::*;
    ///
    /// let model = Model::load_ram("model.safetensors")?;
    /// let executor = Executor::for_ram(ExecutorForRAMConfig::default())?;
    /// let mut arena = Arena::new_in(&executor, Residency::RAM)?;
    /// let texts = vec![String::from("a caption")];
    /// let call = model.deferred(&executor).text_encode(&texts, Outputs::EMBEDDINGS, DType::F32, &mut arena)?;
    /// # Ok::<(), uform::Error>(())
    /// ```
    ///
    /// Owned texts move into the call, the arena is held by `&mut` as in a blocking call, and the
    /// waited result refers to it:
    ///
    /// ```no_run
    /// use uform::*;
    ///
    /// let model = Model::load_ram("model.safetensors")?;
    /// let executor = Executor::for_ram(ExecutorForRAMConfig::default())?;
    /// let mut arena = Arena::new_in(&executor, Residency::RAM)?;
    /// let texts = vec![String::from("a caption")];
    /// let call = model.deferred(&executor).text_encode(texts, Outputs::EMBEDDINGS, DType::F32, &mut arena)?;
    /// let encoded = call.wait()?;
    /// # Ok::<(), uform::Error>(())
    /// ```
    ///
    /// Rust-only.
    pub fn deferred<'model>(&'model self, executor: &'model Executor) -> On<'model, Model, Deferring> {
        On { handle: self, executor, completion: PhantomData }
    }

    /// Copies a checkpoint file into host memory and packs its products for the CPU; a bare path
    /// loads on the calling thread in BFloat16.
    ///
    /// Calls `uform_model_load_ram`.
    pub fn load_ram<'config>(config: impl Into<ModelLoadRAMConfig<'config>>) -> Result<Self> {
        let config = config.into();
        let progress = lower_progress(&config.progress, config.progress_steps);
        let mut model = Model::null();
        let mut outcome = uform_outcome_t::default();
        unsafe {
            uform_model_load_ram(&mut uform_model_load_ram_t {
                model: &mut model.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: uform_completion_blocking_k,
                path: path_view(config.path)?,
                ram: ram_options(config.memory_domains),
                cpu_class_ceiling: config.cpu_class_ceiling.map_or(0, |ceiling| ceiling as uform_cpu_class_t),
                quantization: config.quantization as uform_dtype_t,
                progress,
            })
        };
        check(outcome).map(|()| model)
    }

    /// Copies a checkpoint held in memory into host memory and packs its products for the CPU.
    ///
    /// Calls `uform_model_load_ram_buffer`.
    pub fn load_ram_buffer<'config>(config: impl Into<ModelLoadRAMBufferConfig<'config>>) -> Result<Self> {
        let config = config.into();
        let progress = lower_progress(&config.progress, config.progress_steps);
        let mut model = Model::null();
        let mut outcome = uform_outcome_t::default();
        unsafe {
            uform_model_load_ram_buffer(&mut uform_model_load_ram_buffer_t {
                model: &mut model.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: uform_completion_blocking_k,
                buffer: config.buffer.into(),
                ram: ram_options(config.memory_domains),
                cpu_class_ceiling: config.cpu_class_ceiling.map_or(0, |ceiling| ceiling as uform_cpu_class_t),
                quantization: config.quantization as uform_dtype_t,
                progress,
            })
        };
        check(outcome).map(|()| model)
    }

    /// Copies a checkpoint file onto the GPUs at `devices`, their positions in what
    /// [`gpu_devices`](crate::gpu_devices) lists, and packs its products on each; naming none fails
    /// with [`Status::InvalidArgument`].
    ///
    /// Calls `uform_model_load_vram`.
    pub fn load_vram<'config>(config: impl Into<ModelLoadVRAMConfig<'config>>, devices: &[i32]) -> Result<Self> {
        let config = config.into();
        let progress = lower_progress(&config.progress, config.progress_steps);
        let mut model = Model::null();
        let mut outcome = uform_outcome_t::default();
        unsafe {
            uform_model_load_vram(&mut uform_model_load_vram_t {
                model: &mut model.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: uform_completion_blocking_k,
                path: path_view(config.path)?,
                vram: vram_options(devices),
                gpu_class_ceiling: config.gpu_class_ceiling.map_or(0, |ceiling| ceiling as uform_gpu_class_t),
                quantization: config.quantization as uform_dtype_t,
                progress,
            })
        };
        check(outcome).map(|()| model)
    }

    /// Copies a checkpoint held in memory onto the GPUs at `devices`, as [`Model::load_vram`] does
    /// a file.
    ///
    /// Calls `uform_model_load_vram_buffer`.
    pub fn load_vram_buffer<'config>(
        config: impl Into<ModelLoadVRAMBufferConfig<'config>>,
        devices: &[i32],
    ) -> Result<Self> {
        let config = config.into();
        let progress = lower_progress(&config.progress, config.progress_steps);
        let mut model = Model::null();
        let mut outcome = uform_outcome_t::default();
        unsafe {
            uform_model_load_vram_buffer(&mut uform_model_load_vram_buffer_t {
                model: &mut model.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: uform_completion_blocking_k,
                buffer: config.buffer.into(),
                vram: vram_options(devices),
                gpu_class_ceiling: config.gpu_class_ceiling.map_or(0, |ceiling| ceiling as uform_gpu_class_t),
                quantization: config.quantization as uform_dtype_t,
                progress,
            })
        };
        check(outcome).map(|()| model)
    }
}

/// What a verb answers through `Receiver`: what the call produced,
/// or a [`Deferred`](crate::Deferred).
pub(crate) type Deferrable<'model, Receiver, Verb> =
    <<Receiver as ModelVerbs<'model>>::Completion as Completion>::Deferrable<'model, Verb>;

/// Every verb of the model header, written once for every receiver: `&Model` blocks on the calling
/// thread, and the [`On`] that [`Model::on`] or [`Model::deferred`] makes runs on an executor.
///
/// A blocking receiver answers what the call produced; a deferring one answers a
/// [`Deferred`](crate::Deferred) that cannot outlive the model. [`EncodeVerbs`](crate::EncodeVerbs)
/// extends it with the forward passes.
///
/// Rust-only.
pub trait ModelVerbs<'model>: Copy {
    /// [`Blocking`] or [`Deferring`].
    type Completion: Completion;

    /// The model this receiver reaches and the executor its calls run on.
    #[doc(hidden)]
    fn handles(&self) -> Handles;

    /// Reports the model's geometry and placement in one call.
    ///
    /// Calls `uform_model_describe`.
    fn describe(self) -> Deferrable<'model, Self, ModelDescribe> {
        <Self::Completion as Completion>::answer(ModelDescribe {
            handles: self.handles(),
            description: uform_model_description_t::default(),
        })
    }
}

impl<'model> ModelVerbs<'model> for &'model Model {
    type Completion = Blocking;

    fn handles(&self) -> Handles {
        Handles { handle: self.handle, executor: ptr::null_mut(), made_on: ptr::null_mut() }
    }
}

impl<'model, Completion: crate::types::Completion> ModelVerbs<'model> for On<'model, Model, Completion> {
    type Completion = Completion;

    fn handles(&self) -> Handles {
        Handles { handle: self.handle.handle, executor: self.executor.handle, made_on: ptr::null_mut() }
    }
}

// endregion: Model

// region: Calls

/// A report of the model's geometry; see [`ModelVerbs::describe`].
///
/// Calls `uform_model_describe`.
pub struct ModelDescribe {
    handles: Handles,
    description: uform_model_description_t,
}

// Safety: the only pointer the description holds is the static capabilities name.
unsafe impl Send for ModelDescribe {}

impl Calling for ModelDescribe {
    type Arguments = uform_model_describe_t;
    type Output = ModelDescription;
    type Inputs = ();

    fn arguments(&mut self, outcome: *mut uform_outcome_t, completion: uform_completion_t) -> Result<Self::Arguments> {
        Ok(uform_model_describe_t {
            model: self.handles.handle,
            executor: self.handles.executor,
            outcome,
            completion,
            description: &mut self.description,
        })
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { uform_model_describe(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<ModelDescription>, ()) {
        let described = self.description;
        let description = status.and_then(|()| {
            Ok(ModelDescription {
                dimensions: described.dimensions,
                context: described.context,
                quantization: DType::from_raw(described.quantization)
                    .ok_or(fail(Status::Internal, "the library reported a quantization this binding cannot name"))?,
                memory_usage: described.memory_usage,
                cpu_class: CPUClass::from_raw(described.cpu_class),
                gpu_class: GPUClass::from_raw(described.gpu_class),
                token_width: described.token_width,
                choice_temperature_groups: described.choice_temperature_groups,
            })
        });
        (description, ())
    }
}

// endregion: Calls

// region: Tests

#[cfg(test)]
mod tests {
    use core::ops::ControlFlow;

    use super::*;
    use crate::testing;
    use crate::types::ExecutorForRAMConfig;

    #[test]
    fn a_loaded_model_describes_itself_on_every_receiver() {
        if !testing::keeps(DType::BF16) {
            return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES");
        }
        let checkpoint = testing::checkpoint();
        let model = Model::load_ram_buffer(&checkpoint).unwrap();
        let local = model.describe().unwrap();
        assert_eq!(local.quantization, DType::BF16);
        assert!(local.dimensions != 0 && local.context != 0);

        let executor = testing::executor();
        assert_eq!(model.on(&executor).describe().unwrap(), local);
        assert_eq!(model.deferred(&executor).describe().unwrap().wait().unwrap(), local);
    }

    /// Serial and a family this CPU does not run cap a load at serial, and a build of one class
    /// loads it or refuses both, while an executor's ceiling caps no load.
    #[test]
    fn a_ceiling_loads_the_best_class_under_it() {
        if !testing::keeps(DType::BF16) {
            return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES");
        }
        let checkpoint = testing::checkpoint();
        let class_under = |executor: Option<&Executor>, cpu_class_ceiling: Option<CPUClass>| {
            let defaults = ModelLoadRAMBufferConfig::from(&checkpoint);
            let config = ModelLoadRAMBufferConfig { executor, cpu_class_ceiling, ..defaults };
            let description = Model::load_ram_buffer(config).and_then(|model| model.describe());
            description.map(|description| (description.cpu_class, description.gpu_class)).map_err(|error| error.status)
        };
        let uncapped = class_under(None, None);
        let is_monoversioned = uncapped == Ok((Some(CPUClass::Monoversioned), None));
        for ceiling in [CPUClass::Serial, CPUClass::WASM64Extended] {
            match class_under(None, Some(ceiling)) {
                Err(status) => assert!(is_monoversioned && status == Status::Unsupported, "{status}"),
                Ok(classes) => {
                    let expected = if is_monoversioned { CPUClass::Monoversioned } else { CPUClass::Serial };
                    assert_eq!(classes, (Some(expected), None));
                }
            }
        }
        let capped = Executor::for_ram(ExecutorForRAMConfig {
            cpu_class_ceiling: Some(CPUClass::Serial),
            threads: 1,
            ..ExecutorForRAMConfig::default()
        });
        match capped {
            Err(error) => assert!(is_monoversioned && error.status == Status::Unsupported, "{error}"),
            Ok(capped) => assert_eq!(class_under(Some(&capped), None), uncapped),
        }
    }

    #[test]
    fn loads_refuse_what_they_cannot_read() {
        if !testing::keeps(DType::BF16) {
            return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES");
        }
        let missing = Model::load_ram("/nonexistent/uform/model.safetensors");
        assert_eq!(missing.unwrap_err().status, Status::IO);
        let empty = Model::load_ram_buffer(&[0u8; 0][..]);
        assert!(empty.is_err(), "an empty checkpoint holds no model");
        let config =
            ModelLoadRAMBufferConfig { quantization: DType::F64, ..ModelLoadRAMBufferConfig::from(&[1u8; 16][..]) };
        assert!(Model::load_ram_buffer(config).is_err(), "blocks run in bf16 or e4m3");
        let unplaced = Model::load_vram_buffer(&[1u8; 16][..], &[]);
        assert_eq!(unplaced.unwrap_err().status, Status::InvalidArgument, "a load names its GPUs");
    }

    #[test]
    fn loads_refuse_a_dtype_the_build_leaves_out() {
        let left_out: Vec<DType> =
            [DType::BF16, DType::E4M3].into_iter().filter(|&dtype| !testing::keeps(dtype)).collect();
        if left_out.is_empty() {
            return testing::skipped("needs a dtype UFORM_ENCODER_DTYPES leaves out");
        }
        let checkpoint = testing::checkpoint();
        for quantization in left_out {
            let config =
                ModelLoadRAMBufferConfig { quantization, ..ModelLoadRAMBufferConfig::from(checkpoint.as_slice()) };
            assert_eq!(Model::load_ram_buffer(config).unwrap_err().status, Status::Unsupported);
        }
    }

    #[test]
    fn a_stopped_load_creates_no_model() {
        if !testing::keeps(DType::BF16) {
            return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES");
        }
        let checkpoint = testing::checkpoint();
        let mut stop = |_, _| ControlFlow::Break(());
        let config = ModelLoadRAMBufferConfig {
            progress: Some(Progress::new(&mut stop)),
            ..ModelLoadRAMBufferConfig::from(checkpoint.as_slice())
        };
        assert_eq!(Model::load_ram_buffer(config).unwrap_err().status, Status::Cancelled);
    }
}

// endregion: Tests
