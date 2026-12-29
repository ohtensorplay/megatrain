# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Computer-Use Agent (CUA) canonical geometry and action parsing exports."""

from mega_spec.cua import (
    CUA_COORD_DIGEST_DOMAIN,
    CUA_VERIFY_BUNDLE_DOMAIN,
    CoordinateSpaceSpec,
    CUAAction,
    CUAActionSpaceSpec,
    CUAConfigError,
    CUADeploymentVerificationBundle,
    CUAGoldenSample,
    CUAObservationFrame,
    CUASafetyPolicy,
    CUAToolProfile,
    ScreenGeometry,
    parse_cua_actions,
    smart_resize_dimensions,
)

__all__ = [
    "CUA_COORD_DIGEST_DOMAIN",
    "CUA_VERIFY_BUNDLE_DOMAIN",
    "CUAAction",
    "CUAActionSpaceSpec",
    "CUAConfigError",
    "CUADeploymentVerificationBundle",
    "CUAGoldenSample",
    "CUAObservationFrame",
    "CUASafetyPolicy",
    "CUAToolProfile",
    "CoordinateSpaceSpec",
    "ScreenGeometry",
    "parse_cua_actions",
    "smart_resize_dimensions",
]
