//! Browser bridge over the maintained Paramend compact inference path.
//!
//! This crate is a thin C-ABI adapter, not a second inference engine. It calls
//! [`paramend::perception::Mirage`] for loading, receipt validation,
//! preprocessing, encoder execution, proposal decoding, masks, OCR and semantic
//! generation. The host writes bytes into linear memory, calls an export, and
//! reads a UTF-8 JSON result.
//!
//! No wasm-bindgen is required: the module exports plain functions and owns its
//! memory. `paramend_alloc` returns a buffer the host writes into; `paramend_result_ptr` /
//! `paramend_result_len` expose the last JSON response.
//!
//! Timings inside the JSON are zero for browser builds because
//! `wasm32-unknown-unknown` has no monotonic clock in `std`. The host measures
//! wall time around `paramend_describe`; those host measurements are the reported
//! browser durations.
// The C-ABI boundary is the documented exception. Every `#[unsafe(no_mangle)]`
// declaration is required by the plain wasm interface. Inputs are looked up in
// the allocation registry; no raw pointer is dereferenced.
#![allow(unsafe_code)]

use paramend::perception::{DescribeOptions, Mirage};
use std::{cell::RefCell, sync::Arc};

struct Loaded {
    model: Mirage,
    info: serde_json::Value,
    kind: &'static str,
    archive_bytes: Arc<[u8]>,
    original_bytes: Option<Arc<[u8]>>,
}

thread_local! {
    /// Slot 0 is the original archive, slot 1 the adapted archive. Keeping both
    /// resident lets the preview compare them under identical settings without
    /// re-instantiating the wasm module or reloading 21 MB archives per run.
    static MODEL: RefCell<[Option<Loaded>; 2]> = const { RefCell::new([None, None]) };
    static RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static SCRATCH: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
}

fn slot_index(slot: u32) -> Option<usize> {
    usize::try_from(slot).ok().filter(|slot| *slot < 2)
}

fn reply(body: serde_json::Value, failed: bool) -> i32 {
    let bytes = serde_json::to_vec(&body).unwrap_or_else(|error| {
        format!("{{\"ok\":false,\"error\":\"serialise: {error}\"}}").into_bytes()
    });
    RESULT.with(|result| *result.borrow_mut() = bytes);
    i32::from(failed)
}

fn failure(error: impl std::fmt::Display) -> i32 {
    reply(
        serde_json::json!({"ok": false, "error": error.to_string()}),
        true,
    )
}

// Bound host staging buffers separately from memory used by the model itself.
const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_SCRATCH_BYTES: usize = 128 * 1024 * 1024;

fn input<R>(
    pointer: *const u8,
    len: usize,
    consume: impl FnOnce(&[u8]) -> anyhow::Result<R>,
) -> anyhow::Result<R> {
    if len == 0 {
        return consume(&[]);
    }
    SCRATCH.with(|scratch| {
        let scratch = scratch.borrow();
        let buffer = scratch
            .iter()
            .find(|buffer| buffer.as_ptr() == pointer)
            .ok_or_else(|| anyhow::anyhow!("input pointer is not a live paramend_alloc buffer"))?;
        let bytes = buffer
            .get(..len)
            .ok_or_else(|| anyhow::anyhow!("input extent exceeds paramend_alloc buffer"))?;
        consume(bytes)
    })
}

fn load(
    archive: &[u8],
    original: Option<&[u8]>,
    receipt: Option<&str>,
    kind: &'static str,
) -> anyhow::Result<Loaded> {
    let bytes: Arc<[u8]> = Arc::from(archive);
    let model = match (original, receipt) {
        (Some(original), Some(receipt)) => {
            Mirage::load_compact_receipt_bytes(bytes.clone(), original, receipt)?
        }
        (None, None) => Mirage::load_compact_bytes(bytes.clone())?,
        _ => anyhow::bail!("adapted loading requires both original bytes and a receipt"),
    };
    anyhow::ensure!(
        model.is_compact(),
        "browser bridge only admits compact archives"
    );
    let info = paramend::compact::inspect_archive(archive, original)?;
    Ok(Loaded {
        model,
        info,
        kind,
        archive_bytes: bytes,
        original_bytes: original.map(Arc::from),
    })
}

/// Allocate `len` zeroed bytes and return a pointer the host can write to.
///
/// Returns null for zero length, a length above 64 MiB, total staging above
/// 128 MiB, or allocation failure. A nonzero failure also sets an error result.
/// Input functions accept only a live allocation's base pointer and an extent
/// no larger than that allocation. Clearing scratch invalidates all pointers.
#[unsafe(no_mangle)]
pub extern "C" fn paramend_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let used: usize = scratch.iter().map(Vec::len).sum();
        if len > MAX_INPUT_BYTES || len > MAX_SCRATCH_BYTES.saturating_sub(used) {
            failure("input staging limit exceeded (64 MiB per input, 128 MiB total)");
            return std::ptr::null_mut();
        }
        let mut buffer = Vec::new();
        if let Err(error) = buffer.try_reserve_exact(len) {
            failure(format!("input allocation failed: {error}"));
            return std::ptr::null_mut();
        }
        buffer.resize(len, 0);
        let pointer = buffer.as_mut_ptr();
        scratch.push(buffer);
        pointer
    })
}

/// Drop every allocation made by [`paramend_alloc`] and every stored result.
#[unsafe(no_mangle)]
pub extern "C" fn paramend_free() {
    SCRATCH.with(|scratch| scratch.borrow_mut().clear());
    RESULT.with(|result| result.borrow_mut().clear());
    MODEL.with(|model| *model.borrow_mut() = [None, None]);
}

/// Release host-written input buffers while keeping loaded models and the last
/// result. Call after reading a response, before the next request.
#[unsafe(no_mangle)]
pub extern "C" fn paramend_clear_scratch() {
    SCRATCH.with(|scratch| scratch.borrow_mut().clear());
}

/// Length of the last JSON response.
#[unsafe(no_mangle)]
pub extern "C" fn paramend_result_len() -> usize {
    RESULT.with(|result| result.borrow().len())
}

/// Pointer to the last JSON response. Valid until the next call or `paramend_free`.
#[unsafe(no_mangle)]
pub extern "C" fn paramend_result_ptr() -> *const u8 {
    RESULT.with(|result| result.borrow().as_ptr())
}

/// Load the genuine original compact archive from bytes.
///
/// Returns 0 on success. The response names the archive identity and includes
/// the inspected structure.
#[unsafe(no_mangle)]
pub extern "C" fn paramend_load_original(slot: u32, pointer: *const u8, len: usize) -> i32 {
    let Some(slot) = slot_index(slot) else {
        return failure("slot must be 0 or 1");
    };
    match input(pointer, len, |bytes| load(bytes, None, None, "original")) {
        Ok(loaded) => {
            let body = serde_json::json!({
                "ok": true,
                "slot": slot,
                "kind": loaded.kind,
                "model_sha256": loaded.model.model_sha256(),
                "archive_sha256": loaded.model.archive_sha256(),
                "compact": loaded.model.is_compact(),
                "inspect": loaded.info,
            });
            MODEL.with(|model| model.borrow_mut()[slot] = Some(loaded));
            reply(body, false)
        }
        Err(error) => failure(error),
    }
}

/// Load a validated adapted archive from bytes, original bytes and receipt JSON.
///
/// The receipt is parsed and checked by the maintained loader; a hash mismatch,
/// an undeclared changed record or an untrusted base fails closed.
#[unsafe(no_mangle)]
pub extern "C" fn paramend_load_adapted(
    slot: u32,
    pointer: *const u8,
    len: usize,
    original_pointer: *const u8,
    original_len: usize,
    receipt_pointer: *const u8,
    receipt_len: usize,
) -> i32 {
    let Some(slot) = slot_index(slot) else {
        return failure("slot must be 0 or 1");
    };
    let loaded = input(pointer, len, |bytes| {
        input(original_pointer, original_len, |original| {
            input(receipt_pointer, receipt_len, |receipt_bytes| {
                let receipt = std::str::from_utf8(receipt_bytes)
                    .map_err(|_| anyhow::anyhow!("receipt is not UTF-8"))?;
                load(bytes, Some(original), Some(receipt), "adapted")
            })
        })
    });
    match loaded {
        Ok(loaded) => {
            let body = serde_json::json!({
                "ok": true,
                "slot": slot,
                "kind": loaded.kind,
                "model_sha256": loaded.model.model_sha256(),
                "archive_sha256": loaded.model.archive_sha256(),
                "compact": loaded.model.is_compact(),
                "changed_records": loaded.info["changed_records"],
                "inspect": loaded.info,
            });
            MODEL.with(|model| model.borrow_mut()[slot] = Some(loaded));
            reply(body, false)
        }
        Err(error) => failure(error),
    }
}

/// Inspect the loaded model without executing it.
#[unsafe(no_mangle)]
pub extern "C" fn paramend_model_info(slot: u32) -> i32 {
    let Some(slot) = slot_index(slot) else {
        return failure("slot must be 0 or 1");
    };
    MODEL.with(|model| match model.borrow()[slot].as_ref() {
        Some(loaded) => reply(
            serde_json::json!({
                "ok": true,
                "slot": slot,
                "kind": loaded.kind,
                "model_sha256": loaded.model.model_sha256(),
                "archive_sha256": loaded.model.archive_sha256(),
                "archive_bytes": loaded.archive_bytes.len(),
                "original_bytes": loaded.original_bytes.as_ref().map(|b| b.len()),
                "inspect": loaded.info,
            }),
            false,
        ),
        None => failure("no model loaded"),
    })
}

/// Unload one model slot and release its archive and decoded components.
#[unsafe(no_mangle)]
pub extern "C" fn paramend_unload(slot: u32) -> i32 {
    let Some(slot) = slot_index(slot) else {
        return failure("slot must be 0 or 1");
    };
    MODEL.with(|model| model.borrow_mut()[slot] = None);
    reply(serde_json::json!({"ok": true, "slot": slot}), false)
}

/// Run the complete maintained perception path on interleaved RGB8.
///
/// `options` is optional UTF-8 JSON matching `DescribeOptions`; an empty slice
/// uses the maintained defaults. The response is the serialized
/// `PerceptionResult`. Out-of-range dimensions, non-UTF-8 options and model
/// execution errors are returned as JSON errors, not traps where possible.
#[unsafe(no_mangle)]
pub extern "C" fn paramend_describe(
    slot: u32,
    width: usize,
    height: usize,
    rgb_pointer: *const u8,
    rgb_len: usize,
    options_pointer: *const u8,
    options_len: usize,
) -> i32 {
    let Some(slot) = slot_index(slot) else {
        return failure("slot must be 0 or 1");
    };
    let options = match input(options_pointer, options_len, |bytes| {
        if bytes.is_empty() {
            Ok(DescribeOptions::default())
        } else {
            serde_json::from_slice::<DescribeOptions>(bytes)
                .map_err(|error| anyhow::anyhow!("invalid options: {error}"))
        }
    }) {
        Ok(options) => options,
        Err(error) => return failure(error),
    };
    let Some(expected) = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(3))
    else {
        return failure("image extent overflows");
    };
    if width == 0 || height == 0 {
        return failure("image dimensions must be positive");
    }
    if expected != rgb_len {
        return failure(format!(
            "RGB extent differs: {width}x{height} needs {expected} bytes, got {}",
            rgb_len
        ));
    }
    let result = input(rgb_pointer, rgb_len, |rgb| {
        MODEL.with(|model| {
            let models = model.borrow();
            let loaded = models[slot]
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no model loaded"))?;
            loaded.model.describe(rgb, [width, height], &options)
        })
    });
    match result {
        Ok(result) => reply(
            serde_json::json!({"ok": true, "slot": slot, "result": result}),
            false,
        ),
        Err(error) => failure(error),
    }
}

#[cfg(target_family = "wasm")]
mod rng {
    fn unsupported02(_dest: &mut [u8]) -> Result<(), getrandom02::Error> {
        Err(getrandom02::Error::UNSUPPORTED)
    }
    getrandom02::register_custom_getrandom!(unsupported02);

    #[unsafe(no_mangle)]
    extern "Rust" fn __getrandom_v03_custom(
        _dest: *mut u8,
        _len: usize,
    ) -> Result<(), getrandom03::Error> {
        Err(getrandom03::Error::UNSUPPORTED)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error() -> String {
        RESULT.with(|result| {
            let json: serde_json::Value = serde_json::from_slice(&result.borrow()).unwrap();
            assert_eq!(json["ok"], false);
            json["error"].as_str().unwrap().to_owned()
        })
    }

    #[test]
    fn invalid_and_expired_host_buffers_return_errors() {
        paramend_free();
        assert_eq!(paramend_load_original(0, std::ptr::null(), 16), 1);
        assert!(error().contains("not a live paramend_alloc"));
        let pointer = paramend_alloc(8);
        assert!(!pointer.is_null());
        assert_eq!(paramend_load_original(0, pointer, 9), 1);
        assert!(error().contains("exceeds paramend_alloc"));
        paramend_clear_scratch();
        assert_eq!(paramend_load_original(0, pointer, 8), 1);
        assert!(error().contains("not a live paramend_alloc"));
    }

    #[test]
    fn staging_limit_rejects_before_allocating() {
        paramend_free();
        assert!(paramend_alloc(MAX_INPUT_BYTES + 1).is_null());
        assert!(error().contains("staging limit exceeded"));
        SCRATCH.with(|scratch| assert!(scratch.borrow().is_empty()));
    }

    #[test]
    fn invalid_image_and_slot_return_explicit_errors() {
        paramend_free();
        assert_eq!(paramend_unload(2), 1);
        assert!(error().contains("slot"));
        assert_eq!(
            paramend_describe(0, 0, 0, std::ptr::null(), 0, std::ptr::null(), 0),
            1
        );
        assert!(error().contains("positive"));
        assert_eq!(
            paramend_describe(0, usize::MAX, 2, std::ptr::null(), 0, std::ptr::null(), 0),
            1
        );
        assert!(error().contains("overflows"));
        assert_eq!(paramend_model_info(0), 1);
        assert!(error().contains("no model loaded"));
    }
}
