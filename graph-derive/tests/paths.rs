use std::{path::Path, process::Command};
#[test]
fn standalone_consumers_resolve_runtime_paths() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let target = root.join("../target/derive-consumers");
    for fixture in ["default", "renamed", "explicit", "itself"] {
        let manifest = root.join("tests/fixtures").join(fixture).join("Cargo.toml");
        let output = Command::new(env!("CARGO"))
            .arg(if fixture == "itself" { "test" } else { "run" })
            .arg("--offline")
            .arg("--manifest-path")
            .arg(&manifest)
            .arg("--target-dir")
            .arg(&target)
            .output()
            .expect("launch independent Cargo consumer");
        assert!(
            output.status.success(),
            "consumer {fixture}:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
