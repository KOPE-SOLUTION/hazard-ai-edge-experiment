# Security Policy

## Supported Versions

This repository is experimental and primarily supports the latest main branch.
Older commits may not receive security updates.

| Version | Supported |
|---------|-----------|
| main    | Yes       |
| older   | No        |

## Reporting a Vulnerability

If you discover a security issue related to:
- Model execution
- Edge TPU runtime integration
- Dependency vulnerabilities

Please report it privately via GitHub Issues or contact the maintainer directly.

Do NOT publicly disclose critical vulnerabilities before a fix is available.

## Dependency Risks

This project depends on:
- TensorFlow / tflite-runtime
- ONNX / onnxruntime
- Ultralytics
- Coral Edge TPU runtime

Always check upstream repositories for security advisories.
