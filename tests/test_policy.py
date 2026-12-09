import asyncio
import math
import json
import time
from dataclasses import replace
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pytest
from grpclib import GRPCError, Status
from PIL import Image
from viam.components.arm import Arm, JointPositions
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.errors import MethodNotImplementedError
from viam.media.video import CameraMimeType, ViamImage
from viam.operations import Operation
from viam.proto.app.robot import ComponentConfig
from viam.proto.service.mlmodel import Metadata, TensorInfo
from viam.utils import dict_to_struct

from viam_arm_policy.cosmos_policy import CosmosConfig, CosmosPolicy
from viam_arm_policy.policy import (
    CAMERA_ALIASES,
    CAMERA_KEYS,
    SAFETY_PROFILES,
    Config,
    Policy,
    _read_policy_contract,
)
from viam_arm_policy.wire import ACTION_TENSOR, CONTRACT_EXTRA, pack_message, unpack_message


def _image(width, height, color):
    output = BytesIO()
    Image.new("RGB", (width, height), color).save(output, "PNG")
    return ViamImage(output.getvalue(), CameraMimeType.PNG)


class FakeCamera:
    def __init__(self, image):
        self.image = image

    async def get_images(self):
        return [self.image], None


class FakeArm:
    def __init__(self, joints=None, *, block=False):
        self.joints = list(joints or [0.0] * 6)
        self.targets = []
        self.stops = 0
        self.target_times = []
        self.streamed_batches = []
        self.stream_started = asyncio.Event()
        self.release = asyncio.Event()
        self.block = block

    async def get_joint_positions(self):
        return JointPositions(values=[np.degrees(value) for value in self.joints])

    async def move_through_joint_positions_streamed(self, batches):
        async for batch in batches:
            self.streamed_batches.append(batch)
            self.stream_started.set()
            if self.block:
                await self.release.wait()
            else:
                started = time.monotonic()
                for point in batch[1:]:
                    delay = started + point.time.total_seconds() - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    self.targets.append(
                        [np.radians(value) for value in point.positions]
                    )
                    self.target_times.append(time.monotonic())
                if self.targets:
                    self.joints = list(self.targets[-1])
            yield Arm.TrajectoryUpdate()

    async def stop(self):
        self.stops += 1
        self.release.set()

    async def do_command(self, command):
        raise AssertionError(f"arm received custom command: {command}")


class FakeGripper:
    """Position gripper on the Viam API scale (0=closed, 1=open); SetPercentOpen blocks."""

    def __init__(self, delay=0.0, *, percent_open=1.0, error=None, read_error=None):
        self.percent_open_calls = []
        self.percent_open = percent_open
        self.stops = 0
        self.delay = delay
        self.error = error
        self.read_error = read_error
        self.in_flight = 0
        self.max_in_flight = 0
        self.cancelled = 0
        self.call_started = asyncio.Event()

    @property
    def targets(self):
        """Commanded targets in the contract convention (0=open, 1=closed)."""
        return [1.0 - value for value in self.percent_open_calls]

    async def get_percent_open(self):
        if self.read_error is not None:
            raise self.read_error
        return self.percent_open

    async def set_percent_open(self, percent_open):
        self.percent_open_calls.append(percent_open)
        self.call_started.set()
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.in_flight -= 1
        if self.error is not None:
            raise self.error
        self.percent_open = percent_open

    async def do_command(self, command):
        raise AssertionError(f"gripper received custom command: {command}")

    async def stop(self):
        self.stops += 1


class FakeSocket:
    def __init__(self, response=None, block=False):
        self.response = response
        self.block = block
        self.sent = []
        self.closed = asyncio.Event()

    async def send(self, data):
        self.sent.append(data)

    async def recv(self):
        if self.block:
            await self.closed.wait()
        return self.response

    async def close(self):
        self.closed.set()


class FakeWorld:
    async def do_command(self, command):
        assert command == {"command": "get_prop_pose", "prop": "pick_block"}
        return {
            "prop": "pick_block",
            "pose": {"position": [0.3, 0.0, 0.02]},
        }


class FakeCosmos(CosmosPolicy, register=False):
    """The real MLModel service with its WebSocket replaced by a FakeSocket."""

    def __init__(self, socket):
        super().__init__("cosmos")
        self.socket = socket
        self._config = CosmosConfig(model_path="/tmp/policy-model")

    async def _connect(self):
        return self.socket


class FakePolicy(Policy, register=False):
    def __init__(
        self,
        response,
        *,
        arm=None,
        gripper=None,
        block=False,
        gripper_mode="position",
        fps=20.0,
    ):
        super().__init__("policy")
        self._world = FakeWorld()
        self._arm = arm or FakeArm()
        self._gripper = gripper or FakeGripper()
        self._fixed_camera = FakeCamera(_image(1280, 720, (1, 2, 3)))
        self._fixed_camera_2 = None
        self._wrist_camera = FakeCamera(_image(640, 480, (4, 5, 6)))
        self.socket = FakeSocket(response, block)
        self._policy_model = FakeCosmos(self.socket)
        self._config.policy_model = "cosmos"
        self._config.prompt = "pick"
        self._config.contract.embodiment.gripper_mode = gripper_mode
        self._config.contract.conditioning_fps = fps
        self._config.binary_gripper_settle_sec = 0.0
        self._config._profile = SAFETY_PROFILES[
            ("lite6", "lite6_gripper")
            if gripper_mode == "binary"
            else ("ur20", "robotiq_2f_85")
        ]
        self._ready = True


class PhysicalFakeArm:
    def __init__(self, *, block=False):
        self.joints_deg = [0.0] * 6
        self.streamed_batches = []
        self.stream_started = asyncio.Event()
        self.release = asyncio.Event()
        self.block = block
        self.stops = 0

    async def get_joint_positions(self):
        return JointPositions(values=list(self.joints_deg))

    async def move_through_joint_positions_streamed(self, batches):
        async for batch in batches:
            self.streamed_batches.append(batch)
            self.stream_started.set()
            if self.block:
                await self.release.wait()
            else:
                await asyncio.sleep(batch[-1].time.total_seconds())
            self.joints_deg = list(batch[-1].positions)
            yield Arm.TrajectoryUpdate()

    async def stop(self):
        self.stops += 1
        self.release.set()

    async def do_command(self, command):
        raise AssertionError(f"physical arm received custom command: {command}")


class PhysicalFakeGripper:
    def __init__(self):
        self.commands = []
        self.stops = 0

    async def open(self):
        self.commands.append(("open", time.monotonic()))

    async def grab(self):
        self.commands.append(("close", time.monotonic()))
        return False

    async def stop(self):
        self.stops += 1

    async def get_percent_open(self):
        raise AssertionError("binary gripper state is last-commanded, not measured")

    async def set_percent_open(self, percent_open):
        raise AssertionError("binary gripper received a percent-open target")

    async def do_command(self, command):
        raise AssertionError(f"physical gripper received custom command: {command}")


def _actions():
    result = np.zeros((32, 7), dtype=np.float32)
    result[:, 6] = 0.25
    return result


def _config(attrs):
    return ComponentConfig(name="policy", attributes=dict_to_struct(attrs))


def _write_contract(tmp_path, arm_model="ur20", fps: float = 20.0):
    profile = next(
        profile
        for profile in SAFETY_PROFILES.values()
        if profile.arm_model == arm_model
    )
    gripper_mode = "binary" if profile.gripper_model == "lite6_gripper" else "position"
    gripper_units = "binary" if gripper_mode == "binary" else "normalized"
    contract = {
        "schema_version": 3,
        "embodiment": {
            "arm_model": profile.arm_model,
            "gripper_model": profile.gripper_model,
            "gripper_mode": gripper_mode,
            "joint_names": list(profile.joint_names),
        },
        "action_schema": {
            "key": "action",
            "type": "absolute_joint_target",
            "shape": [7],
            "names": [*profile.joint_names, "gripper"],
            "units": [*(["rad"] * 6), gripper_units],
            "fps": fps,
            "gripper_convention": "0=open, 1=closed",
        },
        "observation_schema": {
            "joint_names": list(profile.joint_names),
            "joint_units": "rad",
            "gripper_units": gripper_units,
            "gripper_convention": "0=open, 1=closed",
            "camera_keys": list(CAMERA_KEYS),
            "camera_aliases": CAMERA_ALIASES,
        },
        "framework": {"action_space": "joint_pos", "joint_count": 6, "use_state": True},
        "transform": {
            "camera_keys": list(CAMERA_KEYS),
            "camera_aliases": CAMERA_ALIASES,
        },
        "action_chunk_size": 32,
        "conditioning_fps": fps,
        "domain_name": "droid_lerobot",
    }
    path = tmp_path / f"{arm_model}-policy-contract.json"
    path.write_text(json.dumps(contract))
    return path, contract, profile


def test_policy_config_requires_exact_contract_and_typed_dependency_names(tmp_path):
    contract_path, _, profile = _write_contract(tmp_path)
    attrs = {
        "world": "sim-world",
        "arm": "pick-arm",
        "gripper": "pick-gripper",
        "fixed_camera": "scene-cam",
        "fixed_camera_2": "third-cam",
        "wrist_camera": "wrist-cam",
        "policy_model": "cosmos",
        "prompt": "pick",
        "policy_contract_path": str(contract_path),
    }
    dependencies, optional = Policy.validate_config(_config(attrs))
    assert list(dependencies) == [
        "sim-world",
        "pick-arm",
        "pick-gripper",
        "scene-cam",
        "wrist-cam",
        "third-cam",
        "cosmos",
    ]
    assert list(optional) == []
    with pytest.raises(ValueError, match="action_chunk_size"):
        Policy.validate_config(_config({**attrs, "action_chunk_size": 31}))
    with pytest.raises(ValueError, match="fixed_camera_width"):
        Policy.validate_config(_config({**attrs, "fixed_camera_width": 960}))
    with pytest.raises(ValueError, match="fixed_camera_width"):
        Policy.validate_config(_config({**attrs, "fixed_camera_width": 640}))
    Policy.validate_config(
        _config({**attrs, "fixed_camera_width": 640, "fixed_camera_height": 360})
    )
    with pytest.raises(ValueError, match="policy_model"):
        Policy.validate_config(_config({**attrs, "policy_model": ""}))
    Policy.validate_config(_config({**attrs, "max_reach_m": profile.max_reach_m + 1}))
    Policy.validate_config(
        _config(
            {
                **attrs,
                "conditioner_algorithm": "toppra",
                "action_prefix_duration_sec": 1.0,
            }
        )
    )
    with pytest.raises(ValueError, match="conditioner_algorithm"):
        Policy.validate_config(_config({**attrs, "conditioner_algorithm": "unknown"}))
    with pytest.raises(ValueError, match="binary_gripper_settle_sec"):
        Policy.validate_config(_config({**attrs, "binary_gripper_settle_sec": -1}))
    with pytest.raises(ValueError, match="set only one"):
        Policy.validate_config(
            _config(
                {
                    **attrs,
                    "action_prefix_steps": 8,
                    "action_prefix_duration_sec": 1.0,
                }
            )
        )
    # The inference server moved to the cosmos MLModel service; the controller
    # ignores its attributes instead of owning them.
    for removed in (
        "server_uri",
        "model_path",
        "model_data_root",
        "policy_server_host",
        "model_source",
        "hf_token",
    ):
        config = Config.model_validate({**attrs, removed: "owner/policy"})
        assert not hasattr(config, removed)


def test_policy_config_derives_workcell_defaults(tmp_path):
    contract_path, _, _ = _write_contract(tmp_path)
    config = Config.model_validate({"policy_contract_path": str(contract_path)})

    assert config.dependencies == (
        "pick-arm",
        "pick-gripper",
        "scene-cam",
        "wrist-cam",
        "third-cam",
    )
    assert config.policy_model is None
    assert config.conditioner_algorithm == "toppra"
    assert config.deadline_tolerance_sec == 0.5
    assert config.prompt is None


def _model_attrs() -> dict[str, str]:
    return {
        "arm": "pick-arm",
        "gripper": "pick-gripper",
        "fixed_camera": "scene-cam",
        "wrist_camera": "wrist-cam",
        "prompt": "pick",
        "policy_model": "cosmos",
    }


def test_policy_model_or_contract_path_is_required():
    attrs = _model_attrs()
    Policy.validate_config(_config(attrs))
    without_model = {key: value for key, value in attrs.items() if key != "policy_model"}
    with pytest.raises(ValueError, match="policy_contract_path or policy_model"):
        Policy.validate_config(_config(without_model))


class FakeContractModel:
    """Stands in for the MLModel dependency; `contract_json` None means not deployed yet."""

    def __init__(self, contract_json=None):
        self.contract_json = contract_json
        self.calls = 0

    async def metadata(self, **kwargs):
        self.calls += 1
        if self.contract_json is None:
            raise RuntimeError("policy contract is not available yet")
        return Metadata(
            name="cosmos",
            output_info=[
                TensorInfo(
                    name=ACTION_TENSOR,
                    extra=dict_to_struct({CONTRACT_EXTRA: self.contract_json}),
                )
            ],
        )


def test_readiness_fetches_contract_from_policy_model(tmp_path, monkeypatch):
    _, contract, _ = _write_contract(tmp_path)
    model = FakeContractModel()
    monkeypatch.setattr(
        Policy, "_dependency", staticmethod(lambda deps, api, name, kind: model)
    )
    policy = Policy("policy")
    policy.reconfigure(_config(_model_attrs()), {})
    assert policy._status.state == "wait_contract"

    async def scenario():
        status = await policy.do_command({"command": "status"})
        assert status["state"] == "wait_contract"
        assert "not available yet" in status["last_error"]
        with pytest.raises(RuntimeError, match="not ready"):
            await policy.do_command({"command": "execute"})
        model.contract_json = json.dumps(contract)
        assert (await policy.do_command({"command": "status"}))["state"] == "ready"
        fetched = model.calls
        # Ready state is cached until the next reconfigure.
        assert (await policy.do_command({"command": "status"}))["state"] == "ready"
        assert model.calls == fetched
        model.contract_json = "not json"
        policy.reconfigure(_config(_model_attrs()), {})
        assert (await policy.do_command({"command": "status"}))["state"] == "wait_contract"
        assert not policy._ready

    asyncio.run(scenario())


def _model_backed_policy(tmp_path, *, arm=None):
    _, contract, _ = _write_contract(tmp_path)
    policy = FakePolicy(pack_message({"action": _actions()}), arm=arm)
    config = Config.model_validate(
        {**_model_attrs(), "world": None, "action_prefix_duration_sec": 0.1}
    )
    config._contract = Config._unconfigured().contract
    config._profile = policy._config.profile
    policy._config = config
    policy._ready = False
    policy._policy_model._contract_json = json.dumps(contract)
    return policy


def test_first_execute_resolves_configured_duration_after_metadata(tmp_path):
    async def scenario():
        policy = _model_backed_policy(tmp_path)
        result = await policy.do_command({"command": "execute"})
        assert result["state"] == "completed"
        assert len(policy._arm.targets) == 2
        assert result["safety_profile"] == "ur20-robotiq-sim-v1"

    asyncio.run(scenario())


@pytest.mark.parametrize("interrupt", ["stop", "close"])
def test_interrupt_during_metadata_prevents_execution(tmp_path, interrupt):
    async def scenario():
        policy = _model_backed_policy(tmp_path)
        started, release = asyncio.Event(), asyncio.Event()
        metadata = policy._policy_model.metadata

        async def delayed_metadata():
            started.set()
            await release.wait()
            return await metadata()

        policy._policy_model.metadata = delayed_metadata
        task = asyncio.create_task(
            policy.do_command({"command": "execute", "action_prefix_steps": 1})
        )
        await asyncio.wait_for(started.wait(), 1)
        if interrupt == "close":
            await policy.close()
        else:
            await policy.do_command({"command": "stop"})
        release.set()
        with pytest.raises(RuntimeError, match="cancelled|closed"):
            await task
        assert policy._arm.targets == []
        assert policy._gripper.targets == []
        assert policy.socket.sent == []

    asyncio.run(scenario())


@pytest.mark.parametrize("metadata_fails", [False, True])
def test_late_metadata_status_preserves_active_run(tmp_path, metadata_fails):
    async def scenario():
        arm = FakeArm(block=True)
        policy = _model_backed_policy(tmp_path, arm=arm)
        started, release = asyncio.Event(), asyncio.Event()
        metadata = policy._policy_model.metadata

        async def delayed_metadata():
            if not started.is_set():
                started.set()
                await release.wait()
                if metadata_fails:
                    raise RuntimeError("metadata unavailable")
            return await metadata()

        policy._policy_model.metadata = delayed_metadata
        status_task = asyncio.create_task(policy.do_command({"command": "status"}))
        await asyncio.wait_for(started.wait(), 1)
        execution = asyncio.create_task(
            policy.do_command({"command": "execute", "action_prefix_steps": 2})
        )
        try:
            await asyncio.wait_for(arm.stream_started.wait(), 5)
            before = await policy.do_command({"command": "status"})
            release.set()
            after = await status_task
            assert after["run_id"] == before["run_id"]
            assert after["prompt"] == "pick"
            assert after["state"] == before["state"]
            assert after["raw_action_chunks"] == before["raw_action_chunks"]
        finally:
            release.set()
            arm.release.set()
            result = await execution
            await status_task
        assert result["state"] == "completed"
        assert result["chunks_inferred"] == 1
        assert result["run_id"] == before["run_id"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "command",
    [
        {},
        {"command": "status", "unexpected": True},
        {"command": "policy_server", "action": "restart"},
        {"command": "policy_server", "action": "start", "model_path": "/tmp/model"},
        {"command": "models/download"},
        {"command": "models/list"},
    ],
)
def test_do_command_rejects_invalid_payloads(command):
    async def scenario():
        policy = Policy("invalid-command")
        with pytest.raises(ValueError):
            await policy.do_command(command)

    asyncio.run(scenario())


def test_execute_requires_request_or_configured_prompt():
    async def scenario():
        policy = FakePolicy(pack_message({"action": _actions()}))
        policy._config.prompt = None
        with pytest.raises(
            ValueError,
            match="execute requires prompt because no default prompt is configured",
        ):
            await policy.do_command({"command": "execute"})

        result = await policy.do_command(
            {
                "command": "execute",
                "prompt": "place the part",
                "action_prefix_steps": 1,
            }
        )
        assert result["state"] == "completed"
        assert result["prompt"] == "place the part"

    asyncio.run(scenario())


def test_contract_selects_matching_profile_and_rejects_wrong_joint_order(tmp_path):
    path, contract, profile = _write_contract(tmp_path, "lite6")
    loaded, selected = _read_policy_contract(str(path))
    assert loaded.model_dump(mode="json") == contract
    assert loaded.embodiment.gripper_mode == "binary"
    assert loaded.observation_schema.gripper_units == "binary"
    assert selected is profile

    contract["action_schema"]["names"][0:2] = reversed(
        contract["action_schema"]["names"][0:2]
    )
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="action schema"):
        _read_policy_contract(str(path))


def test_contract_accepts_dynamic_rate_and_rejects_rate_disagreement(tmp_path):
    path, contract, _ = _write_contract(tmp_path, "lite6", fps=15.0)
    loaded, _ = _read_policy_contract(str(path))
    assert loaded.action_schema.fps == 15.0
    assert loaded.conditioning_fps == 15.0

    policy = Policy("rate")
    policy._config._contract = loaded
    assert policy._period_s == pytest.approx(1.0 / 15.0)

    contract["conditioning_fps"] = 20.0
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="action_schema.fps"):
        _read_policy_contract(str(path))


def test_lite6_and_ur20_position_limits_cannot_be_interchanged():
    policy = FakePolicy(b"")
    actions = _actions()
    actions[:, 1] = 2.7
    actions[:, 6] = 2.0
    history = [np.asarray(actions[0, :6]), np.asarray(actions[0, :6])]

    policy._config._profile = SAFETY_PROFILES[("lite6", "lite6_gripper")]
    with pytest.raises(ValueError, match="lite6 joint position"):
        policy._validate_actions(actions, history, dynamics=False)
    policy._config._profile = SAFETY_PROFILES[("ur20", "robotiq_2f_85")]
    with pytest.raises(ValueError, match="gripper"):
        policy._validate_actions(actions, history, dynamics=False)


def test_fk_workspace_rejection_is_atomic():
    policy = FakePolicy(b"")
    policy._config.workspace_task_min_m = (10.0, 10.0, 10.0)
    policy._config.workspace_task_max_m = (11.0, 11.0, 11.0)
    with pytest.raises(ValueError, match="task workspace"):
        policy._validate_actions(_actions(), [np.zeros(6), np.zeros(6)], dynamics=False)


def test_arm_observation_uses_standard_degree_api():
    async def scenario():
        expected = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6]
        policy = FakePolicy(b"", arm=FakeArm(joints=expected))

        observation = await policy._observation("pick")

        assert observation["observation/joint_position"] == pytest.approx(expected)

    asyncio.run(scenario())


def test_observation_accepts_either_fixed_size_unless_one_is_configured():
    async def scenario():
        policy = FakePolicy(b"")
        policy._fixed_camera = FakeCamera(_image(640, 360, (1, 2, 3)))
        observation = await policy._observation("pick")
        assert observation["observation/exterior_image_1_left"].shape == (360, 640, 3)

        policy._fixed_camera = FakeCamera(_image(960, 540, (1, 2, 3)))
        with pytest.raises(ValueError, match="1280x720 or 640x360"):
            await policy._observation("pick")

        policy._fixed_camera = FakeCamera(_image(640, 360, (1, 2, 3)))
        policy._config.fixed_camera_width = 1280
        policy._config.fixed_camera_height = 720
        with pytest.raises(ValueError, match="expected 1280x720$"):
            await policy._observation("pick")

    asyncio.run(scenario())


def test_observation_uses_configured_second_fixed_camera():
    async def scenario():
        policy = FakePolicy(b"")
        policy._fixed_camera_2 = FakeCamera(_image(1280, 720, (7, 8, 9)))

        observation = await policy._observation("pick")

        assert tuple(observation["observation/exterior_image_1_left"][0, 0]) == (
            1,
            2,
            3,
        )
        assert tuple(observation["observation/exterior_image_2_left"][0, 0]) == (
            7,
            8,
            9,
        )

    asyncio.run(scenario())


def test_valid_execution_sends_exact_protocol_and_timestamped_prefix():
    async def scenario():
        policy = FakePolicy(
            pack_message({"action": _actions(), "server_timing": {"infer_ms": 3.5}})
        )
        result = await policy.do_command(
            {"command": "execute", "action_prefix_steps": 3}
        )
        assert result["state"] == "completed"
        assert result["actions_executed"] == 3
        assert result["executed_prefixes"] == 1
        assert result["prompt"] == "pick"
        assert np.asarray(result["raw_action_chunks"]).shape == (1, 32, 7)
        assert np.asarray(result["conditioned_action_chunks"]).shape == (1, 32, 7)
        assert result["conditioning"][0]["conditioned"] is False
        assert result["conditioning"][0]["selected_prefix_steps"] == 3
        assert len(policy._arm.targets) == len(policy._gripper.targets) == 3
        assert len(policy._arm.streamed_batches) == 1
        points = policy._arm.streamed_batches[0]
        assert [point.time.total_seconds() for point in points] == pytest.approx(
            [0.0, 0.05, 0.1, 0.15]
        )
        assert points[0].positions == [0.0] * 6
        observation = unpack_message(policy.socket.sent[0])
        assert set(observation) == {
            "prompt",
            "observation/wrist_image_left",
            "observation/exterior_image_1_left",
            "observation/exterior_image_2_left",
            "observation/joint_position",
            "observation/gripper_position",
        }
        intervals = np.diff(policy._arm.target_times)
        assert intervals == pytest.approx([0.05, 0.05], abs=0.02)
        assert observation["prompt"] == "pick"
        assert observation["observation/wrist_image_left"].shape == (480, 640, 3)
        assert observation["observation/exterior_image_1_left"].shape == (720, 1280, 3)
        assert observation["observation/wrist_image_left"].dtype == np.uint8
        assert observation["observation/joint_position"].dtype == np.float32
        assert observation["observation/joint_position"].shape == (6,)
        assert observation["observation/gripper_position"].shape == (1,)
        np.testing.assert_array_equal(
            observation["observation/exterior_image_1_left"],
            observation["observation/exterior_image_2_left"],
        )
        status = await policy.do_command({"command": "status"})
        assert status["state"] == "completed"
        assert policy._arm.stops and policy._gripper.stops

    asyncio.run(scenario())


def test_binary_lite6_stops_at_gripper_barrier_and_settles():
    async def scenario():
        actions = _actions()
        actions[:4, 6] = [0.0, 0.75, 0.75, 0.2]
        actions[:, 6] = 1.0 - actions[:, 6]  # sent inverted, as the server does
        arm = PhysicalFakeArm()
        gripper = PhysicalFakeGripper()
        policy = FakePolicy(
            pack_message({"action": actions}),
            arm=arm,
            gripper=gripper,
            gripper_mode="binary",
        )

        result = await policy.do_command(
            {"command": "execute", "action_prefix_steps": 4}
        )

        assert result["state"] == "completed"
        assert result["gripper_mode"] == "binary"
        assert result["actions_executed"] == 2
        assert len(arm.streamed_batches) == 1
        points = arm.streamed_batches[0]
        assert [point.time.total_seconds() for point in points] == pytest.approx(
            [0.0, 0.05, 0.1]
        )
        assert points[0].positions == [0.0] * 6
        assert [command for command, _ in gripper.commands] == ["close"]
        timing = result["actuation_timing"][0]
        assert timing == {
            "gripper_mode": "binary",
            "requested_steps": 4,
            "scheduled_steps": 2,
            "barrier_transition": "grab",
            "settle_sec": 0.0,
            "elapsed_sec": pytest.approx(0.1, abs=0.025),
            "max_dispatch_lateness_sec": 0.0,
        }
        assert arm.stops and gripper.stops

    asyncio.run(scenario())


def test_each_binary_run_starts_from_the_configured_gripper_state():
    async def scenario():
        actions = _actions()
        actions[:4, 6] = [0.0, 0.75, 0.75, 0.75]
        gripper = PhysicalFakeGripper()
        policy = FakePolicy(
            pack_message({"action": actions}),
            arm=PhysicalFakeArm(),
            gripper=gripper,
            gripper_mode="binary",
        )

        for _ in range(2):
            result = await policy.do_command(
                {"command": "execute", "action_prefix_steps": 4}
            )
            assert result["state"] == "completed"

        # The second run closes again: it does not inherit "closed" from the first.
        assert [command for command, _ in gripper.commands] == ["close", "close"]

    asyncio.run(scenario())


def test_physical_stop_cancels_stream_and_stops_viam_resources():
    async def scenario():
        arm = PhysicalFakeArm(block=True)
        gripper = PhysicalFakeGripper()
        policy = FakePolicy(
            pack_message({"action": _actions()}),
            arm=arm,
            gripper=gripper,
            gripper_mode="binary",
        )
        executing = asyncio.create_task(
            policy.do_command({"command": "execute", "action_prefix_steps": 20})
        )
        await asyncio.wait_for(arm.stream_started.wait(), timeout=1.0)

        stopped = await policy.do_command({"command": "stop"})
        result = await asyncio.wait_for(executing, timeout=1.0)

        assert result["state"] == stopped["state"] == "stopped"
        assert arm.stops and gripper.stops

    asyncio.run(scenario())


def test_duration_prefix_executes_exact_20_hz_horizon():
    async def scenario():
        policy = FakePolicy(pack_message({"action": _actions()}))

        result = await policy.do_command(
            {
                "command": "execute",
                "action_prefix_duration_sec": 0.5,
                "conditioner_algorithm": "toppra",
                "progress_prop": "pick_block",
            }
        )

        assert result["state"] == "completed"
        assert result["actions_executed"] == 10
        assert result["conditioning"][0]["selected_prefix_duration_s"] == 0.5
        assert result["conditioning"][0]["algorithm"] == (
            "toppra-spline-time-parameterizer"
        )
        assert len(policy._arm.targets) == 10
        assert [record["phase"] for record in result["progress"]] == [
            "before_prefix",
            "after_prefix",
        ]
        assert all("tcp_to_prop_distance_m" in record for record in result["progress"])

    asyncio.run(scenario())


@pytest.mark.parametrize("world", [None, "sim-world"])
def test_configured_controller_executes_without_implicit_world(tmp_path, world):
    async def scenario():
        contract_path, _, _ = _write_contract(tmp_path)
        arm = FakeArm()
        gripper = FakeGripper()
        model = FakeCosmos(FakeSocket(pack_message({"action": _actions()})))
        typed_arm = Mock(spec=Arm, wraps=arm)
        typed_arm.move_through_joint_positions_streamed = (
            arm.move_through_joint_positions_streamed
        )
        dependencies = {
            Arm.get_resource_name("pick-arm"): typed_arm,
            Gripper.get_resource_name("pick-gripper"): Mock(spec=Gripper, wraps=gripper),
            Camera.get_resource_name("scene-cam"): Mock(
                spec=Camera, wraps=FakeCamera(_image(1280, 720, (1, 2, 3)))
            ),
            Camera.get_resource_name("wrist-cam"): Mock(
                spec=Camera, wraps=FakeCamera(_image(640, 480, (4, 5, 6)))
            ),
            model.get_resource_name("cosmos"): model,
        }
        attrs = {
            **_model_attrs(),
            "fixed_camera_2": "",
            "policy_contract_path": str(contract_path),
        }
        policy = Policy("policy")
        if world is not None:
            attrs["world"] = world
            with pytest.raises(ValueError, match="missing typed world"):
                policy.reconfigure(_config(attrs), dependencies)
            dependencies[Generic.get_resource_name(world)] = arm
            with pytest.raises(ValueError, match="missing typed world"):
                policy.reconfigure(_config(attrs), dependencies)
            dependencies[Generic.get_resource_name(world)] = Mock(
                spec=Generic, wraps=FakeWorld()
            )
        else:
            required, _ = Policy.validate_config(_config(attrs))
            assert "sim-world" not in required

        policy.reconfigure(_config(attrs), dependencies)
        result = await policy.do_command(
            {"command": "execute", "action_prefix_steps": 1}
        )
        assert result["state"] == "completed"
        assert len(arm.targets) == len(gripper.targets) == 1

        progress_command = {
            "command": "execute",
            "action_prefix_steps": 1,
            "progress_prop": "pick_block",
        }
        if world is None:
            with pytest.raises(ValueError, match="progress_prop requires"):
                await policy.do_command(progress_command)
            assert len(arm.targets) == len(gripper.targets) == 1
        else:
            result = await policy.do_command(progress_command)
            assert result["state"] == "completed"
            assert all("tcp_to_prop_distance_m" in item for item in result["progress"])

    asyncio.run(scenario())


def test_finite_gripper_outputs_are_projected_to_actuator_limits():
    async def scenario():
        actions = _actions()
        actions[:3, 6] = (-0.4, 1.4, -0.2)
        actions[:, 6] = 1.0 - actions[:, 6]  # sent inverted, as the server does
        policy = FakePolicy(pack_message({"action": actions}))

        result = await policy.do_command(
            {"command": "execute", "action_prefix_steps": 3}
        )

        assert result["state"] == "completed"
        assert policy._gripper.targets == [0.0, 1.0, 0.0]
        assert result["conditioning"][0]["gripper_projection_max"] == pytest.approx(
            0.4, abs=1e-6
        )

    asyncio.run(scenario())


def test_default_toppra_late_workspace_violation_executes_safe_prefix():
    async def scenario():
        actions = _actions().astype(np.float64)
        actions[4:, 0] = 0.4
        policy = FakePolicy(pack_message({"action": actions}))
        profile = SAFETY_PROFILES[("ur20", "robotiq_2f_85")]
        policy._config._profile = replace(
            profile,
            workspace_floor_m=0.1,
            fk=lambda joints, _offset: (
                0.2,
                0.0,
                0.3 if float(joints[0]) < 0.2 else 0.0,
            ),
        )

        result = await policy.do_command(
            {"command": "execute", "action_prefix_steps": 8}
        )

        assert result["state"] == "completed"
        assert result["actions_executed"] == 5
        diagnostics = result["conditioning"][0]
        assert diagnostics["validation_scope"] == "selected_conditioned_prefix"
        assert "workspace floor" in diagnostics["deferred_horizon_rejection_reason"]
        assert diagnostics["rejection_reason"] == ""

    asyncio.run(scenario())


def test_prefix_truncates_before_first_unsafe_conditioned_target():
    async def scenario():
        actions = _actions().astype(np.float64)
        actions[1:, 0] = 0.4
        policy = FakePolicy(pack_message({"action": actions}))
        profile = SAFETY_PROFILES[("ur20", "robotiq_2f_85")]
        policy._config._profile = replace(
            profile,
            workspace_floor_m=0.1,
            fk=lambda joints, _offset: (
                0.2,
                0.0,
                0.3 if float(joints[0]) < 0.2 else 0.0,
            ),
        )

        result = await policy.do_command(
            {"command": "execute", "action_prefix_steps": 8}
        )

        assert result["state"] == "completed"
        assert 0 < result["actions_executed"] < 8
        diagnostics = result["conditioning"][0]
        assert diagnostics["validated_prefix_steps"] == result["actions_executed"]
        assert "workspace floor" in diagnostics["prefix_truncation_reason"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "action,error",
    [
        (np.zeros((31, 7), dtype=np.float32), "shape"),
        (np.full((32, 7), np.nan, dtype=np.float32), "finite"),
        (
            np.column_stack((np.full((32, 6), 7.0), np.zeros(32))).astype(np.float32),
            "position",
        ),
    ],
)
def test_malformed_nonfinite_and_unsafe_chunks_move_nothing(action, error):
    async def scenario():
        policy = FakePolicy(pack_message({"action": action}))
        result = await policy.do_command({"command": "execute"})
        assert result["state"] == "failed"
        assert error in result["error"]
        if action.shape == (32, 7) and np.isfinite(action).all():
            assert np.asarray(result["raw_action_chunks"]).shape == (1, 32, 7)
        assert policy._arm.targets == []
        assert policy._gripper.targets == []
        assert policy._arm.stops and policy._gripper.stops

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "action,error",
    [
        (np.zeros((31, 7), dtype=np.float32), "shape"),
        (np.full((32, 7), np.nan, dtype=np.float32), "finite"),
    ],
)
@pytest.mark.parametrize("rejection_budget", [0, 1])
def test_invalid_model_tensors_hold_before_requery(action, error, rejection_budget):
    async def scenario():
        policy = FakePolicy(None)

        class SequenceSocket(FakeSocket):
            def __init__(self):
                super().__init__()
                self.responses = iter(
                    [
                        pack_message({"action": action}),
                        pack_message({"action": _actions()}),
                    ]
                )

            async def recv(self):
                assert policy._arm.targets == []
                assert policy._arm.streamed_batches == []
                assert policy._gripper.targets == []
                return next(self.responses)

        policy.socket = SequenceSocket()
        policy._policy_model.socket = policy.socket
        result = await policy.do_command(
            {
                "command": "execute",
                "action_prefix_steps": 1,
                "max_chunks": 2,
                "max_consecutive_rejections": rejection_budget,
            }
        )
        if rejection_budget:
            assert result["state"] == "completed"
            assert result["inference_responses"] == result["chunks_inferred"] == 2
            assert result["rejected_chunks"] == 1
            assert result["executed_prefixes"] == result["actions_executed"] == 1
            assert len(policy._arm.streamed_batches) == 1
            assert len(policy._arm.targets) == len(policy._gripper.targets) == 1
            assert np.asarray(result["raw_action_chunks"]).shape == (1, 32, 7)
        else:
            assert result["state"] == "failed"
            assert error in result["error"]
            assert result["inference_responses"] == 1
            assert policy._arm.streamed_batches == []
            assert policy._arm.targets == []
            assert policy._gripper.targets == []
        assert policy._arm.stops and policy._gripper.stops

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "invalid",
    [
        np.zeros((31, 7), dtype=np.float32),
        np.full((32, 7), np.nan, dtype=np.float32),
    ],
)
def test_held_chunk_does_not_relabel_previously_executed_chunk(invalid):
    async def scenario():
        policy = FakePolicy(None)

        class SequenceSocket(FakeSocket):
            def __init__(self):
                super().__init__()
                self.responses = iter([_actions(), invalid, _actions()])
                self.received = 0

            async def recv(self):
                if self.received == 2:
                    assert len(policy._arm.targets) == 1
                    assert len(policy._gripper.targets) == 1
                self.received += 1
                return pack_message({"action": next(self.responses)})

        policy._policy_model.socket = SequenceSocket()
        result = await policy.do_command(
            {
                "command": "execute",
                "max_chunks": 3,
                "action_prefix_steps": 1,
                "max_consecutive_rejections": 1,
            }
        )
        assert result["state"] == "completed"
        assert result["actions_executed"] == 2
        assert result["rejected_chunks"] == 1
        first, held, last = result["conditioning"]
        assert first["rejection_reason"] == last["rejection_reason"] == ""
        assert not first.get("held") and not last.get("held")
        assert held["held"] and held["rejection_reason"]

    asyncio.run(scenario())


def test_text_error_fails_closed_before_motion():
    async def scenario():
        policy = FakePolicy("server traceback")
        result = await policy.do_command({"command": "execute"})
        assert result["state"] == "failed"
        assert "text error" in result["error"]
        assert not policy._arm.targets and not policy._gripper.targets

    asyncio.run(scenario())


def test_stop_cancels_inference_and_holds_both_resources():
    async def scenario():
        policy = FakePolicy(None, block=True)
        executing = asyncio.create_task(policy.do_command({"command": "execute"}))
        while not policy.socket.sent:
            await asyncio.sleep(0)
        stopped = await policy.do_command({"command": "stop"})
        result = await executing
        assert result["state"] == stopped["state"] == "stopped"
        assert policy._arm.targets == [] and policy._gripper.targets == []
        assert policy._arm.stops and policy._gripper.stops
        await policy.close()
        await policy.close()

    asyncio.run(scenario())


def test_sdk_operation_cancellation_stops_inference():
    async def scenario():
        policy = FakePolicy(None, block=True)
        cancelled = asyncio.Event()
        operation = Operation("policy.execute", cancelled)
        executing = asyncio.create_task(
            policy.do_command({"command": "execute"}, viam_operation=operation)
        )
        while not policy.socket.sent:
            await asyncio.sleep(0)
        cancelled.set()
        result = await asyncio.wait_for(executing, timeout=0.5)
        assert result["state"] == "stopped"
        assert not policy._arm.targets and not policy._gripper.targets
        assert policy._arm.stops and policy._gripper.stops

    asyncio.run(scenario())


def test_position_gripper_inverts_contract_convention_at_the_api():
    async def scenario():
        actions = _actions()
        actions[:2, 6] = (0.2, 0.9)
        gripper = FakeGripper(percent_open=0.3)
        policy = FakePolicy(None, gripper=gripper)

        async def infer(inputs):
            # 30% open on the API scale is 0.7 in the contract's 0=open convention.
            assert inputs["observation/gripper_position"].tolist() == pytest.approx([0.7])
            return {"action": actions}

        policy._policy_model.infer = infer
        result = await policy.do_command({"command": "execute", "action_prefix_steps": 2})

        assert result["state"] == "completed"
        assert gripper.percent_open_calls == pytest.approx([0.8, 0.1])
        # The post-prefix readback reports the settled opening in contract units.
        assert result["progress"][-1]["gripper_position"] == pytest.approx(0.9)

    asyncio.run(scenario())


def test_slow_gripper_skips_steps_in_flight_and_delivers_the_final_target():
    async def scenario():
        actions = _actions()
        actions[:6, 6] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
        actions[:, 6] = 1.0 - actions[:, 6]  # sent inverted, as the server does
        gripper = FakeGripper(delay=0.12)
        policy = FakePolicy(pack_message({"action": actions}), gripper=gripper)

        result = await policy.do_command(
            {
                "command": "execute",
                "action_prefix_steps": 6,
                "deadline_tolerance_sec": 0.01,
            }
        )

        # A gripper slower than the step period no longer stalls the step clock.
        assert result["state"] == "completed", result["error"]
        assert result["actions_executed"] == 6
        assert len(policy._arm.targets) == 6
        timing = result["actuation_timing"][0]
        assert timing["max_dispatch_lateness_sec"] <= 0.01
        skipped = timing["gripper_targets_skipped"]
        assert skipped > 0
        # Calls never overlap: intermediate targets are dropped, the first and the
        # latest skipped (final) target are delivered, in order.
        assert gripper.max_in_flight == 1
        sent = gripper.targets
        assert len(sent) == 6 - skipped + 1
        assert sent[0] == pytest.approx(0.1) and sent[-1] == pytest.approx(0.6)
        assert sent == sorted(sent)
        assert policy._gripper_command is None

    asyncio.run(scenario())


def test_background_set_percent_open_failure_fails_the_run():
    async def scenario():
        gripper = FakeGripper(delay=0.07, error=GRPCError(Status.INTERNAL, "jammed"))
        policy = FakePolicy(pack_message({"action": _actions()}), gripper=gripper)

        result = await policy.do_command(
            {"command": "execute", "action_prefix_steps": 4, "max_chunks": 2}
        )

        assert result["state"] == "failed"
        assert "SetPercentOpen failed" in result["error"]
        assert "jammed" in result["error"]
        assert result["executed_prefixes"] == 0
        assert policy._arm.stops and policy._gripper.stops
        assert policy._gripper_command is None

    asyncio.run(scenario())


@pytest.mark.parametrize("final_step", [False, True])
def test_stop_cancels_in_flight_set_percent_open(final_step):
    async def scenario():
        gripper = FakeGripper(delay=60.0)
        policy = FakePolicy(pack_message({"action": _actions()}), gripper=gripper)
        prefix = 1 if final_step else 8
        executing = asyncio.create_task(
            policy.do_command({"command": "execute", "action_prefix_steps": prefix})
        )
        await asyncio.wait_for(gripper.call_started.wait(), timeout=2.0)
        if final_step:
            # The step loop is done; the run waits on the in-flight final target.
            while not policy._arm.targets:
                await asyncio.sleep(0.01)

        stopped = await asyncio.wait_for(policy.do_command({"command": "stop"}), 2.0)
        result = await executing

        assert result["state"] == stopped["state"] == "stopped"
        assert gripper.cancelled == 1 and gripper.in_flight == 0
        assert policy._gripper_command is None
        assert policy._arm.stops and policy._gripper.stops

    asyncio.run(scenario())


def test_hung_set_percent_open_times_out_at_prefix_end():
    async def scenario():
        gripper = FakeGripper(delay=60.0)
        policy = FakePolicy(pack_message({"action": _actions()}), gripper=gripper)
        policy._config.connect_timeout_sec = 0.2

        result = await policy.do_command({"command": "execute", "action_prefix_steps": 2})

        assert result["state"] == "failed"
        assert "gripper SetPercentOpen timed out" in result["error"]
        assert gripper.cancelled == 1 and gripper.in_flight == 0

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "error",
    [
        MethodNotImplementedError("get_percent_open"),
        GRPCError(Status.UNIMPLEMENTED, "unimplemented"),
    ],
)
def test_unimplemented_get_percent_open_fails_with_clear_error(error):
    async def scenario():
        gripper = FakeGripper(read_error=error)
        policy = FakePolicy(pack_message({"action": _actions()}), gripper=gripper)

        result = await policy.do_command({"command": "execute"})

        assert result["state"] == "failed"
        assert "does not implement GetPercentOpen" in result["error"]
        assert "gripper_mode: position" in result["error"]
        assert not policy._arm.targets and not gripper.percent_open_calls
        assert not policy.socket.sent

    asyncio.run(scenario())


def test_per_run_deadline_tolerance_allows_slow_simulator_gripper():
    async def scenario():
        policy = FakePolicy(
            pack_message({"action": _actions()}), gripper=FakeGripper(delay=0.08)
        )

        result = await policy.do_command(
            {
                "command": "execute",
                "action_prefix_steps": 4,
                "deadline_tolerance_sec": 0.15,
            }
        )

        assert result["state"] == "completed"
        assert result["actions_executed"] == 4
        assert result["deadline_tolerance_sec"] == 0.15

    asyncio.run(scenario())


def test_full_validator_uses_measured_history_for_dynamic_limits():
    policy = FakePolicy(b"")
    history = [np.zeros(6), np.full(6, 0.03)]
    actions = _actions().astype(np.float64)
    actions[:, :6] = 0.10
    with pytest.raises(ValueError, match="acceleration"):
        policy._validate_actions(actions, history, dynamics=True)


def _replay_rows(count=64):
    rows = np.zeros((count, 7), dtype=np.float64)
    rows[:, 0] = np.arange(count, dtype=np.float64) * 0.001  # base joint only: TCP height unchanged
    rows[:, 6] = 0.25
    return rows


def test_replay_rows_bypass_policy_server_and_follow_nearest_state():
    async def scenario():
        policy = FakePolicy(None, gripper_mode="binary")  # Lite6 profile
        rows = _replay_rows()
        result = await policy.do_command(
            {
                "command": "execute",
                "action_prefix_steps": 3,
                "max_chunks": 2,
                "replay": {"actions": rows.tolist(), "mode": "nearest"},
            }
        )
        assert result["state"] == "completed"
        assert result["chunks_inferred"] == 2
        assert policy.socket.sent == []
        assert result["server_metadata"]["source"] == "replay"
        frames = [entry["replay_frame"] for entry in result["server_timing"]]
        # arm starts at zero -> row 0; after executing 3 rows it sits on row 2 -> row 2
        assert frames == [0.0, 2.0]
        np.testing.assert_allclose(result["raw_action_chunks"][0], rows[:32], atol=1e-6)
        np.testing.assert_allclose(result["raw_action_chunks"][1], rows[2:34], atol=1e-6)
        assert len(policy._arm.targets) == 6

    asyncio.run(scenario())


def test_replay_clock_mode_and_file_source(tmp_path):
    async def scenario():
        rows = _replay_rows(40)
        path = tmp_path / "episode.json"
        path.write_text(json.dumps({"seed": 3, "actions": rows.tolist()}))
        policy = FakePolicy(None, gripper_mode="binary")  # Lite6 profile
        result = await policy.do_command(
            {
                "command": "execute",
                "action_prefix_steps": 2,
                "max_chunks": 3,
                "replay": {"actions_path": str(path), "mode": "clock", "advance_steps": 16},
            }
        )
        assert result["state"] == "completed"
        frames = [entry["replay_frame"] for entry in result["server_timing"]]
        assert frames == [0.0, 16.0, 32.0]
        # past the end of the recording the chunk holds the last row
        last_chunk = np.asarray(result["raw_action_chunks"][2])
        np.testing.assert_allclose(last_chunk[8:], np.repeat(rows[-1:], 24, axis=0), atol=1e-6)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "replay",
    [
        {},
        {"actions": [[0.0] * 7], "actions_path": "/tmp/x.json"},
        {"actions": [[0.0] * 6]},
        {"actions": [[0.0] * 6 + [1.5]]},
        {"actions": [[0.0] * 7], "advance_steps": 0},
    ],
)
def test_replay_rejects_malformed_specs(replay):
    async def scenario():
        policy = FakePolicy(None, gripper_mode="binary")  # Lite6 profile
        with pytest.raises(Exception):
            await policy.do_command(
                {"command": "execute", "action_prefix_steps": 1, "replay": replay}
            )
        assert policy._arm.targets == []

    asyncio.run(scenario())


def test_lite6_profile_floor_admits_recorded_grasp_height():
    """The recorded Lite6 grasp (viamrobotics/1009-tricam-25, episode 0, frame 99)
    puts the TCP about 7.5 mm above the arm base; the v3 profile must admit it,
    and the old 20 mm floor must be the thing that rejected it."""
    profile = SAFETY_PROFILES[("lite6", "lite6_gripper")]
    grasp_joints = tuple(
        math.radians(value) for value in (-1.7, 62.7, 83.3, 0.0, 20.6, 54.3)
    )
    _x, _y, z = profile.fk(grasp_joints, profile.tcp_offset_m)
    assert profile.name == "lite6-integrated-gripper-sim-v4"
    assert profile.workspace_floor_m == -0.005
    assert 0.0 <= z < 0.02, z
    assert z >= profile.workspace_floor_m


def test_controller_uses_mlmodel_gripper_convention_without_cosmos_compensation():
    async def scenario():
        policy = FakePolicy(None)

        async def infer(inputs):
            assert inputs["observation/gripper_position"].tolist() == [0.0]
            return {"action": _actions()}

        policy._policy_model.infer = infer
        result = await policy.do_command({"command": "execute", "action_prefix_steps": 2})
        assert result["state"] == "completed"
        assert policy._gripper.targets == pytest.approx([0.25, 0.25])

    asyncio.run(scenario())


def test_dataset_replay_retrieves_across_episodes_and_pads_at_episode_end():
    from viam_arm_policy.replay_source import ReplayChunkSource, ReplaySpec

    rows = np.zeros((6, 7), dtype=np.float64)
    rows[:, 0] = [0.0, 0.1, 0.2, 1.0, 1.1, 1.2]  # two episodes along joint 1
    rows[3:, 6] = 1.0  # second episode recorded with the gripper closed
    spec = ReplaySpec(actions=rows.tolist(), episodes=[0, 0, 0, 1, 1, 1], gripper_weight=1.0)
    source = ReplayChunkSource.from_spec(spec)
    assert source.metadata()["episodes"] == 2

    near_second = {
        "observation/joint_position": np.array([1.05, 0, 0, 0, 0, 0], dtype=np.float32),
        "observation/gripper_position": np.array([1.0], dtype=np.float32),
    }
    response = source.respond(near_second)
    assert response["server_timing"]["replay_frame"] == 3.0
    assert response["server_timing"]["replay_episode"] == 1.0
    chunk = response["action"]
    assert chunk.shape == (32, 7)
    assert chunk[:3, 0].tolist() == pytest.approx([1.0, 1.1, 1.2])
    assert chunk[3:, 0].tolist() == pytest.approx([1.2] * 29)  # padded within episode 1

    # Gripper mismatch pushes the match back to the open-gripper episode.
    open_near_second = dict(near_second, **{"observation/gripper_position": np.array([0.0], dtype=np.float32)})
    assert source.respond(open_near_second)["server_timing"]["replay_episode"] == 0.0


def test_action_smoothing_shortens_path_and_keeps_endpoints():
    policy = FakePolicy(b"")
    policy._smoothing_window = 5
    actions = _actions().astype(np.float64)
    ramp = np.linspace(0.0, 0.3, 32)
    actions[:, 0] = ramp + 0.02 * np.where(np.arange(32) % 2 == 0, 1.0, -1.0)
    smoothed = policy._smooth_actions(actions)
    assert smoothed.shape == actions.shape
    assert smoothed[:, 6] == pytest.approx(actions[:, 6])
    before = np.abs(np.diff(actions[:, 0])).sum()
    after = np.abs(np.diff(smoothed[:, 0])).sum()
    assert after < 0.5 * before
    assert smoothed[0, 0] == pytest.approx(actions[0, 0], abs=0.02)
    assert smoothed[-1, 0] == pytest.approx(actions[-1, 0], abs=0.02)
    policy._smoothing_window = 1
    assert policy._smooth_actions(actions) is actions
