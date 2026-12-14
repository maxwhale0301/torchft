// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tonic_build::configure()
        .generate_default_stubs(true)
        .type_attribute(
            "StepIdentity",
            "#[pyo3::pyclass(frozen, get_all, from_py_object)]",
        )
        .type_attribute(
            "CommitCertificate",
            "#[pyo3::pyclass(frozen, get_all, from_py_object)]",
        )
        .type_attribute("CommitDecision", "#[pyo3::pyclass(frozen, get_all)]")
        .type_attribute("GroupResult", "#[pyo3::pyclass(frozen, get_all)]")
        .protoc_arg("--experimental_allow_proto3_optional")
        .compile_protos(&["proto/torchft.proto"], &["proto"])?;
    Ok(())
}
