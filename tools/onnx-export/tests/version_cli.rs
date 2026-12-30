//! Process-level contract for the exporter's version and help switches.
//!
//! The binary is the Cargo-provided executable for this package. Each invocation runs with an
//! empty environment and an empty unrelated working directory, so it cannot depend on the caller's
//! variables, on a checkpoint, on a package path or on files in the current directory.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_onnx-export")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "paramend-onnx-export-{name}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    if let Err(error) = fs::create_dir_all(&dir) {
        panic!("create scratch directory {}: {error}", dir.display());
    }
    dir
}

fn entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = match fs::read_dir(dir) {
        Ok(reader) => reader
            .map(|entry| match entry {
                Ok(entry) => entry.file_name().to_string_lossy().into_owned(),
                Err(error) => panic!("read directory entry: {error}"),
            })
            .collect(),
        Err(error) => panic!("read directory {}: {error}", dir.display()),
    };
    names.sort();
    names
}

fn run(dir: &Path, args: &[&str]) -> Output {
    match Command::new(binary())
        .args(args)
        .current_dir(dir)
        .env_clear()
        .output()
    {
        Ok(output) => output,
        Err(error) => panic!("run {}: {error}", binary()),
    }
}

fn assert_clean_success(dir: &Path, output: &Output, what: &str) {
    assert!(
        output.status.success(),
        "{what}: status {:?}, stderr {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "",
        "{what}: stderr must be empty"
    );
    assert_eq!(entries(dir), Vec::<String>::new(), "{what}: created files");
}

#[test]
fn both_version_switches_print_the_binary_name_and_package_version() {
    let expected = format!("onnx-export {}\n", env!("CARGO_PKG_VERSION"));
    for flag in ["--version", "-V"] {
        let dir = scratch("version");
        let output = run(&dir, &[flag]);
        assert_clean_success(&dir, &output, flag);
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            expected,
            "{flag}: exact version line"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn version_is_answered_before_required_paths_or_assets_are_read() {
    let dir = scratch("version-order");
    for flag in ["--version", "-V"] {
        let output = run(&dir, &[flag]);
        assert!(
            output.status.success(),
            "{flag} must not require --checkpoint"
        );
        assert_eq!(String::from_utf8_lossy(&output.stderr), "");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            format!("onnx-export {}\n", env!("CARGO_PKG_VERSION"))
        );
    }
    assert_eq!(entries(&dir), Vec::<String>::new());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn help_lists_the_help_and_version_switches() {
    let dir = scratch("help");
    for flag in ["--help", "-h"] {
        let output = run(&dir, &[flag]);
        assert_clean_success(&dir, &output, flag);
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        assert!(
            text.starts_with("usage: onnx-export "),
            "{flag}: usage line"
        );
        assert!(text.contains("--help"), "{flag}: help option documented");
        assert!(
            text.contains("--version"),
            "{flag}: version option documented"
        );
        assert!(
            text.contains("-V"),
            "{flag}: short version option documented"
        );
        assert!(
            text.contains("--checkpoint"),
            "{flag}: command usage documented"
        );
    }
    assert_eq!(entries(&dir), Vec::<String>::new());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unknown_options_still_fail_closed() {
    let dir = scratch("unknown");
    for flag in ["--not-an-option", "-Z", "--version-extra"] {
        let output = run(&dir, &[flag]);
        assert!(!output.status.success(), "{flag}: unknown option must fail");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            "",
            "{flag}: no stdout"
        );
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(
            stderr.contains("unknown argument") && stderr.contains(flag),
            "{flag}: refusal names the argument: {stderr}"
        );
    }
    assert_eq!(entries(&dir), Vec::<String>::new());
    let _ = fs::remove_dir_all(&dir);
}
