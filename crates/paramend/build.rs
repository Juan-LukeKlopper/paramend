use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{Error, ErrorKind},
    path::{Path, PathBuf},
    process::Command,
};

/// Collect every `.rs` and `.json` input under `directory`, recording its logical path
/// relative to the package root alongside the physical path.
fn collect(
    directory: &Path,
    root: &Path,
    inputs: &mut Vec<(PathBuf, PathBuf)>,
) -> std::io::Result<()> {
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        if path.is_dir() {
            collect(&path, root, inputs)?;
        } else if path.extension().is_some_and(|x| x == "rs" || x == "json") {
            let logical = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
            inputs.push((logical, path));
        }
    }
    Ok(())
}

/// Resolve the Git commit only when this package is inside its intended, verified
/// product workspace and nothing about that workspace was captured from an unrelated
/// parent directory. In a source extraction (no verified product workspace) or with
/// an untrusted parent `.git`, returns `None` so `PARAMEND_GIT_HEAD` stays unknown.
fn verified_git_head(root: &Path) -> Option<(String, Vec<PathBuf>)> {
    let root_canon = fs::canonicalize(root).ok()?;
    let workspace = root.join("../..");
    let workspace_canon = fs::canonicalize(&workspace).ok()?;
    let git_dir = workspace_canon.join(".git");
    if !git_dir.exists() {
        return None;
    }
    // The package must be at the reviewed workspace member path.
    let member = workspace_canon.join("crates").join("paramend");
    if fs::canonicalize(&member).ok()? != root_canon {
        return None;
    }
    // The workspace manifest and lock must equal the frozen package-local snapshots.
    // This rejects an unrelated parent that merely happens to look like a workspace.
    let snapshot_manifest = fs::read(root.join("src/source_inputs/workspace_Cargo.toml")).ok()?;
    let snapshot_lock = fs::read(root.join("src/source_inputs/workspace_Cargo.lock")).ok()?;
    if fs::read(workspace_canon.join("Cargo.toml")).ok()? != snapshot_manifest {
        return None;
    }
    if fs::read(workspace_canon.join("Cargo.lock")).ok()? != snapshot_lock {
        return None;
    }
    let ceiling = workspace_canon
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| workspace_canon.clone());
    let toplevel = Command::new("git")
        .env("GIT_CEILING_DIRECTORIES", &ceiling)
        .arg("-C")
        .arg(&workspace_canon)
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .ok()?;
    if !toplevel.status.success() {
        return None;
    }
    let top = fs::canonicalize(String::from_utf8(toplevel.stdout).ok()?.trim()).ok()?;
    if top != workspace_canon {
        return None;
    }
    let head = Command::new("git")
        .env("GIT_CEILING_DIRECTORIES", &ceiling)
        .arg("-C")
        .arg(&workspace_canon)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !head.status.success() {
        return None;
    }
    let head_text = String::from_utf8(head.stdout).ok()?.trim().to_owned();
    if head_text.is_empty() {
        return None;
    }
    let mut watch = vec![git_dir.join("HEAD")];
    if let Ok(head_content) = fs::read_to_string(git_dir.join("HEAD"))
        && let Some(reference) = head_content.trim().strip_prefix("ref:")
    {
        let ref_path = git_dir.join(reference.trim());
        if ref_path.is_file() {
            watch.push(ref_path);
        }
    }
    let packed = git_dir.join("packed-refs");
    if packed.is_file() {
        watch.push(packed);
    }
    Some((head_text, watch))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let mut inputs: Vec<(PathBuf, PathBuf)> = Vec::new();
    // Logical names and concatenation order are the historical fingerprint contract.
    // `../../Cargo.lock` is a logical label for the frozen package-local snapshot, not
    // a parent path read.
    inputs.push((
        PathBuf::from("../../Cargo.lock"),
        root.join("src/source_inputs/workspace_Cargo.lock"),
    ));
    inputs.push((PathBuf::from("Cargo.toml"), root.join("Cargo.toml")));
    inputs.push((PathBuf::from("build.rs"), root.join("build.rs")));
    collect(&root.join("src"), &root, &mut inputs)?;
    inputs.sort_by(|a, b| a.0.cmp(&b.0));

    let snapshot_manifest = root.join("src/source_inputs/workspace_Cargo.toml");
    if !snapshot_manifest.is_file() {
        return Err(Box::new(Error::new(
            ErrorKind::NotFound,
            format!(
                "missing package-local workspace manifest snapshot: {}",
                snapshot_manifest.display()
            ),
        )));
    }
    println!("cargo:rerun-if-changed={}", snapshot_manifest.display());

    let mut h = Sha256::new();
    for (logical, physical) in &inputs {
        let metadata = fs::symlink_metadata(physical).map_err(|error| {
            Error::new(
                error.kind(),
                format!(
                    "missing source fingerprint input {}: {error}",
                    physical.display()
                ),
            )
        })?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(Box::new(Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "source fingerprint input is not a regular file: {}",
                    physical.display()
                ),
            )));
        }
        println!("cargo:rerun-if-changed={}", physical.display());
        h.update(logical.as_os_str().as_encoded_bytes());
        h.update(fs::read(physical)?);
    }
    println!("cargo:rustc-env=PARAMEND_SOURCE_SHA256={:x}", h.finalize());

    let rustc = Command::new(env::var("RUSTC")?).arg("--version").output()?;
    if !rustc.status.success() {
        return Err(Box::new(Error::other("failed to determine rustc version")));
    }
    println!(
        "cargo:rustc-env=RUSTC_VERSION_FOR_PARAMEND={}",
        String::from_utf8_lossy(&rustc.stdout).trim()
    );
    println!(
        "cargo:rustc-env=PARAMEND_BUILD_PROFILE={}",
        env::var("PROFILE")?
    );

    if let Some((head, watch)) = verified_git_head(&root) {
        println!("cargo:rustc-env=PARAMEND_GIT_HEAD={head}");
        for path in watch {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    Ok(())
}
