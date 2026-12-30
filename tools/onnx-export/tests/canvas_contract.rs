use anyhow::Result;
use paramend_onnx_export::{
    letterbox_rgb_at, neck_masks_at, postprocessing_document_at, scale_masks_at,
};
#[test]
fn small_canvas_keeps_real_extents_and_graph_contracts() -> Result<()> {
    let p = letterbox_rgb_at(&vec![128; 1000 * 100 * 3], 1000, 100, 64)?;
    assert_eq!((p.width, p.height, p.data.len()), (64, 6, 3 * 64 * 64));
    let masks = scale_masks_at(p.height, p.width, 64)?;
    assert_eq!(masks["mask_32"].1, vec![1, 1, 2, 2]);
    assert_eq!(masks["mask_8"].0.iter().filter(|v| **v == 1.0).count(), 8);
    let (m16, m8) = neck_masks_at(&masks, 64)?;
    assert_eq!((m16.len(), m8.len()), (16, 64));
    let post = postprocessing_document_at(64);
    assert_eq!(post["input"]["shape"], serde_json::json!([1, 8, 8, 10]));
    assert_eq!(post["input"]["grid"], 8);
    assert!(letterbox_rgb_at(&[0; 3], 1, 1, 96).is_err());
    Ok(())
}
