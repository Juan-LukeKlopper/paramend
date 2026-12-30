use anyhow::{Context, Result};
use std::path::Path;
fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    let c = a
        .first()
        .context("config weights-or-base split output [--sealed-final]")?;
    paramend::training::diagnose(
        Path::new(c),
        if a[1] == "base" {
            None
        } else {
            Some(Path::new(&a[1]))
        },
        &a[2],
        Path::new(&a[3]),
        a.get(4).is_some_and(|v| v == "--sealed-final"),
    )
}
