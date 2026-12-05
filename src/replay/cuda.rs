use super::{compact::CandidateRow, GpuTiming};
use crate::policy::mlp::{Activation, MlpModel};
use std::{
    ffi::{c_char, c_void, CStr},
    io,
    ptr::{self, NonNull},
};

#[repr(C)]
pub(super) struct Update {
    pub slot: u64,
    pub row: CandidateRow,
}

unsafe extern "C" {
    fn tvc_cuda_create(
        weights: *const f64,
        size: usize,
        widths: *const u32,
        relu: *const u32,
        layers: u32,
        budget: u64,
        output: *mut *mut c_void,
    ) -> i32;
    fn tvc_cuda_choose(
        context: *mut c_void,
        rows: *const CandidateRow,
        count: u32,
        updates: *const Update,
        update_count: u32,
        resident: bool,
        event: u64,
        rank: *mut u64,
        timing: *mut GpuTiming,
    ) -> i32;
    fn tvc_cuda_error(status: i32) -> *const c_char;
    fn tvc_cuda_device_peak(context: *mut c_void) -> u64;
    fn tvc_cuda_destroy(context: *mut c_void);
}

pub(super) struct Gpu(NonNull<c_void>);

fn check(status: i32) -> io::Result<()> {
    if status == 0 {
        Ok(())
    } else {
        // CUDA provides a static string for every status code.
        let error = unsafe { CStr::from_ptr(tvc_cuda_error(status)) };
        Err(io::Error::other(format!("CUDA replay: {}", error.to_string_lossy())))
    }
}

impl Gpu {
    pub fn new(model: &MlpModel, budget: Option<u64>) -> io::Result<Option<Self>> {
        if model.layers.len() > 8
            || model.layers.iter().any(|layer| {
                layer.weight.len() > 64 || layer.activation == Activation::Tanh
            })
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "CUDA replay supports up to eight layers of width 64, using ReLU or identity"));
        }
        let mut parameters = model.input_mean.clone();
        parameters.extend(&model.input_std);
        let mut widths = Vec::new();
        let mut relu = Vec::new();
        for layer in &model.layers {
            widths.push(layer.bias.len() as u32);
            relu.push(u32::from(layer.activation == Activation::Relu));
            for (bias, row) in layer.bias.iter().zip(&layer.weight) {
                parameters.push(*bias);
                parameters.extend(row);
            }
        }
        let mut context = ptr::null_mut();
        // The CUDA wrapper consumes the host buffers before returning.
        let status = unsafe {
            tvc_cuda_create(parameters.as_ptr(), parameters.len(), widths.as_ptr(),
                            relu.as_ptr(), widths.len() as u32, budget.unwrap_or(u64::MAX), &mut context)
        };
        if status == -1 {
            return Ok(None);
        }
        check(status)?;
        NonNull::new(context).map(|ptr| Some(Self(ptr)))
            .ok_or_else(|| io::Error::other("CUDA context was null"))
    }

    pub fn choose(
        &mut self, rows: &[CandidateRow], updates: Option<&[Update]>, event: u64,
    ) -> io::Result<Option<(u64, GpuTiming)>> {
        let count = u32::try_from(rows.len()).map_err(io::Error::other)?;
        if count == 0 {
            return Err(io::Error::other("CUDA replay received no candidates"));
        }
        let mut timing = GpuTiming::default();
        let mut rank = 0;
        let deltas = updates.unwrap_or_default();
        // Copies, kernels, and the result transfer complete before the call returns.
        let status = unsafe {
            tvc_cuda_choose(self.0.as_ptr(), rows.as_ptr(), count, deltas.as_ptr(),
                           deltas.len() as u32, updates.is_some(), event, &mut rank, &mut timing)
        };
        if status == -1 {
            return Ok(None);
        }
        check(status)?;
        Ok(Some((rank, timing)))
    }

    pub fn peak_device_bytes(&self) -> u64 {
        unsafe { tvc_cuda_device_peak(self.0.as_ptr()) }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // This context has one owner and is released once.
        unsafe { tvc_cuda_destroy(self.0.as_ptr()) }
    }
}
