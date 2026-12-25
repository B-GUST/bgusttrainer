//! License and portability hygiene tests for `bgusttrainer` (D019 Fase 0.3/0.4).
//!
//! SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial

use std::fs;
use std::path::{Path, PathBuf};

fn crate_file(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

#[test]
fn dual_agpl_license_files_and_spdx_are_present() {
    for f in ["LICENSE", "COMMERCIAL_LICENSE.md", "NOTICE"] {
        let content = fs::read_to_string(crate_file(f))
            .unwrap_or_else(|e| panic!("missing {f}: {e}"));
        assert!(!content.trim().is_empty(), "{f} must not be empty");
    }
    let lic = fs::read_to_string(crate_file("LICENSE")).unwrap();
    assert!(lic.contains("GNU AFFERO GENERAL PUBLIC LICENSE"));

    let cargo = fs::read_to_string(crate_file("Cargo.toml")).unwrap();
    assert!(cargo.contains("license = \"AGPL-3.0-only OR LicenseRef-Commercial\""));
}

#[test]
fn no_hardcoded_personal_paths_in_src() {
    let forbidden_a = ["/", "ho", "me", "/", "aug", "ust"].concat();
    let forbidden_b = ["/", "Us", "ers", "/"].concat();
    let mut stack = vec![crate_file("src")];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let p = entry.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                let text = fs::read_to_string(&p).unwrap();
                assert!(
                    !text.contains(&forbidden_a) && !text.contains(&forbidden_b),
                    "hardcoded user path found in {}",
                    p.display()
                );
            }
        }
    }
}
