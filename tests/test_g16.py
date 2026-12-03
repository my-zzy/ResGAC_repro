"""Cross-runtime checks against the user-provided deployment graph."""

from pathlib import Path

import numpy as np
import pytest
import torch

from resgac.controllers.g16 import CONTROLLED, DEFAULT_POS, GAIT_INPUTS, GAIT_OUTPUTS, G16Walker

POLICY = Path(__file__).resolve().parents[1] / "pretrained/g16/unitree_g1_velocity_e2e.onnx"


@pytest.mark.skipif(not POLICY.exists(), reason="User-supplied G16 export is not installed")
def test_g16_matches_export_across_history_gate_and_reset():
    ort = pytest.importorskip("onnxruntime")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(POLICY), options, providers=["CPUExecutionProvider"])
    walker = G16Walker(POLICY, 1)
    rng = np.random.default_rng(42)
    state = {key: value.numpy().copy() for key, value in walker.state.items()}
    for tick in range(45):
        if tick == 30:
            walker.reset()
            state = {key: np.zeros_like(value) for key, value in state.items()}
        quat = rng.normal(0, 0.06, (1, 4)).astype(np.float32)
        quat[:, 0] += 1
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        q = rng.normal(0, 0.1, (1, 29)).astype(np.float32)
        q[:, CONTROLLED] += np.array(DEFAULT_POS, dtype=np.float32)
        cmd = np.array([[0.3, 0.1, -0.2] if tick < 15 or tick >= 30 else [0.0, 0.0, 0.0]], dtype=np.float32)
        inputs = [
            quat,
            rng.normal(0, 0.1, (1, 3)).astype(np.float32),
            cmd,
            q,
            rng.normal(0, 0.3, (1, 29)).astype(np.float32),
        ]
        feed = dict(zip(GAIT_INPUTS[:5], inputs, strict=True)) | state
        reference = dict(zip(GAIT_OUTPUTS, session.run(GAIT_OUTPUTS, feed), strict=True))
        target = walker.step(*(torch.from_numpy(x) for x in inputs))
        np.testing.assert_allclose(target.numpy(), reference["action_joint_pos"], atol=3e-5, rtol=3e-5)
        for key, value in walker.state.items():
            state[key] = reference[key + "_out"]
            np.testing.assert_allclose(value.numpy(), state[key], atol=5e-5, rtol=5e-5)


@pytest.mark.skipif(not POLICY.exists(), reason="User-supplied G16 export is not installed")
def test_g16_reset_is_per_environment():
    walker = G16Walker(POLICY, 3)
    for value in walker.state.values():
        value.fill_(1)
    walker.reset(torch.tensor([1]))
    for value in walker.state.values():
        assert (value[0] == 1).all() and (value[1] == 0).all() and (value[2] == 1).all()
