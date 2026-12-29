# `mega-model` (`mega_spec` + `mega_models`)

Canonical model specifications and modular pure-TensorPlay `nn.Module` library for the **[TensorPlay Mega](https://github.com/ohtensorplay)** ecosystem (Layer 2), housed as a standalone isolated sub-package at `megaTrain/packages/mega-model/`.

`mega-model` has **zero dependency on `megatrain`, `megainfer`, or `megarl`** — cleanly separating model architecture definitions and pure-data configuration schemas from execution runtimes (`megaInfer`, `megaTrain`, `megaRL`) and optional domain recipes (`recipes/`), enforcing an acyclic dependency DAG across the 3 Mega product repositories.

## Architecture Role

| Layer | Location | Responsibility |
| --- | --- | --- |
| **Layer 3 — Recipes** | `megaInfer/recipes` · `megaTrain/recipes` · `megaRL/recipes` | Optional isolated domain engines, RL environments, and paper algorithms |
| **Layer 2 — Models (this package)** | **`megaTrain/packages/mega-model`** (`mega-model`) | Pure-data `mega_spec` schemas + pure-TensorPlay `mega_models` modules |
| **Layer 1 — Runtimes** | [megaInfer](https://github.com/ohtensorplay/megainfer) · [megaTrain](https://github.com/ohtensorplay/megatrain) · [megaRL](https://github.com/ohtensorplay/megarl) | Specialized `TokenRuntime`, `TrainRuntime`, and `OrchestrationRuntime` |
| **Plane 0.5 — Control & Telemetry** | `megaInfer/rust/control-plane` · [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability) | Shared Rust HTTP/IPC/Radix control plane and metrics/evidence ledger |
| **Layer 0 — Substrate** | [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) | Core tensor runtime, `tp.ops.mega`, `tp.accelerator.Graph`, Stax compiler, `tp.serve.GraphRuntime`, `tp.vision` |

## Package Layout

### `mega_spec` (Zero-Dependency Pure Python Stdlib)

Importable without `tensorplay`, GPU drivers, or any serving/training runtime:

- `mega_spec.geometry` — `CausalLMGeometry`, safetensors header inspection, config unwrapping
- `mega_spec.chat` — `ChatTemplateSpec`, `ChatTemplateEngine`, manifest chat payloads
- `mega_spec.digest` / `mega_spec._canonical` — deterministic canonical JSON & SHA-256 digests
- `mega_spec.multimodal` — `VisionTowerGeometry`, `AudioTowerGeometry`, `MultimodalGeometry`
- `mega_spec.diffusion` — `DiTGeometry`, `BlockDiffusionLMGeometry`, `AvatarGeometry`, `UNet2DGeometry`, `AutoencoderKLGeometry`, `DiffusionSchedulerSpec`
- `mega_spec.embodied` — `VLAGeometry`, `WorldModelGeometry`, `LocomotionPolicyGeometry`, `JEPAGeometry`, `ActionSafetyEnvelope`, `DeploymentVerificationBundle`
- `mega_spec.physics` — `PhysicalFieldSpec`, `NeuralOperatorGeometry`, `PhysicsWorldModelGeometry`, `PhysicsVerificationBundle`
- `mega_spec.cua` — `ScreenGeometry`, `CoordinateSpaceSpec`, `CUASafetyPolicy`, `CUADeploymentVerificationBundle`, action parsers

### `mega_models` (Pure Differentiable TensorPlay `nn.Module`s)

Depends only on `tensorplay` and `mega_spec` (zero serving gateway, Triton, or training-loop coupling):

- `mega_models.llm` — `RotaryCache`, `rope_permutation`, `dequantize_fp8_blockwise`, `GatedDeltaNet`, `KimiDeltaAttention`, `GatedRMSNorm`
- `mega_models.vision` — `UniversalVisionTower` (4-D ViT + native 5-D `Conv3d` spatiotemporal patch tubes + dynamic positional embedding adaptation), `UniversalAudioTower`, safetensors loader
- `mega_models.diffusion` — `UniversalDiTModel` (using unified `tp.accelerator.Graph`), `UniversalUNet2D`, `UniversalAutoencoderKL`, `UniversalBlockDiffusionLM`, `AvatarFlowModel`, `UnifiedDiffusionScheduler`, and `mega_models.diffusion.cache`
- `mega_models.embodied` — `ActionFlowExpert`, `UniversalVLAModel`, `UniversalWorldModel`, `AsymmetricActorCritic`, `ActionConditionedJEPA`, `LatentCEMPlanner`
- `mega_models.physics` — `PhysicsAttentionBlock`, `UniversalNeuralOperator`, `PhysicsGroundedWorldModel`
- `mega_models.cua` — CUA model-side geometry & screen-space helpers

## Installation

```bash
pip install --no-build-isolation --no-deps -e .
```

## Quick Usage

```python
from mega_spec.geometry import CausalLMGeometry
from mega_spec.multimodal import VisionTowerGeometry
from mega_models.vision import UniversalVisionTower

spec = VisionTowerGeometry.dinov2()
tower = UniversalVisionTower(spec)
```

## Verification

```bash
pytest -q tests
```

## License

Apache License 2.0.
