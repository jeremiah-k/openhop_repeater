"""Container process supervision for Repeater and plugin manager."""

from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

from repeater.plugins.container_supervisor import ContainerSupervisor, plugin_manager_enabled


class FakeProcess:
    def __init__(self, pid: int, polls: list[int | None]):
        self.pid = pid
        self._polls = list(polls)
        self.returncode = None
        self.wait_calls = []
        self.killed = False

    def poll(self):
        if self._polls:
            value = self._polls.pop(0)
            if value is not None:
                self.returncode = value
            return value
        return self.returncode

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        if self.returncode is None:
            raise subprocess.TimeoutExpired("fake", timeout)
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -signal.SIGKILL


def test_plugin_manager_enabled_honours_config_and_environment(tmp_path: Path):
    config = tmp_path / "config.yaml"
    config.write_text("plugins:\n  enabled: false\n", encoding="utf-8")

    assert plugin_manager_enabled(config, {}) is False
    assert plugin_manager_enabled(config, {"OPENHOP_PLUGIN_MANAGER": "1"}) is False

    config.write_text("plugins:\n  enabled: true\n", encoding="utf-8")
    assert plugin_manager_enabled(config, {}) is True
    assert plugin_manager_enabled(config, {"OPENHOP_PLUGIN_MANAGER": "false"}) is False


def test_supervisor_restarts_failed_manager_and_stops_it_with_repeater():
    manager_one = FakeProcess(101, [1])
    manager_two = FakeProcess(102, [None, None])
    repeater = FakeProcess(201, [None, None, 0])
    processes = [manager_one, repeater, manager_two]
    commands = []
    signalled = []

    def popen(command, **kwargs):
        commands.append((command, kwargs))
        return processes.pop(0)

    def signal_group(process, signum):
        signalled.append((process.pid, signum))
        if process.returncode is None:
            process.returncode = -signum

    supervisor = ContainerSupervisor(
        "/tmp/config.yaml",
        manager_enabled=True,
        popen_factory=popen,
        signal_process_group=signal_group,
        process_group_exists=lambda process: process.pid == manager_one.pid,
        sleep=lambda _seconds: None,
        manager_restart_delay=0,
    )

    assert supervisor.run() == 0
    assert [command for command, _kwargs in commands] == [
        [sys.executable, "-m", "repeater.plugins", "--config", "/tmp/config.yaml"],
        [sys.executable, "-m", "repeater.main", "--config", "/tmp/config.yaml"],
        [sys.executable, "-m", "repeater.plugins", "--config", "/tmp/config.yaml"],
    ]
    assert all(kwargs["start_new_session"] is True for _command, kwargs in commands)
    assert (101, signal.SIGTERM) in signalled
    assert (101, signal.SIGKILL) in signalled
    assert (102, signal.SIGTERM) in signalled
    assert len(manager_two.wait_calls) == 1


def test_shutdown_signal_is_forwarded_to_both_process_groups():
    manager = FakeProcess(301, [None])
    repeater = FakeProcess(302, [None])
    signalled = []

    supervisor = ContainerSupervisor(
        "/tmp/config.yaml",
        manager_enabled=True,
        signal_process_group=lambda process, signum: signalled.append((process.pid, signum)),
    )
    supervisor.manager_process = manager
    supervisor.repeater_process = repeater

    supervisor.request_shutdown(signal.SIGTERM)

    assert signalled == [(302, signal.SIGTERM), (301, signal.SIGTERM)]


def test_repeater_spawn_failure_retires_started_manager():
    import pytest

    manager = FakeProcess(301, [None])
    signalled = []

    def popen(command, **kwargs):
        if command[2] == "repeater.plugins":
            return manager
        raise OSError("cannot start repeater")

    def signal_group(process, signum):
        signalled.append((process.pid, signum))
        process.returncode = -signum

    supervisor = ContainerSupervisor(
        "/tmp/config.yaml",
        manager_enabled=True,
        popen_factory=popen,
        signal_process_group=signal_group,
        stop_plugins_first=True,
    )
    with pytest.raises(OSError, match="cannot start repeater"):
        supervisor.run()
    assert signalled == [(manager.pid, signal.SIGTERM)]
    assert manager.wait_calls


def test_shutdown_inside_manager_spawn_never_starts_repeater():
    manager = FakeProcess(301, [None])
    commands = []
    signalled = []

    def popen(command, **kwargs):
        commands.append(command[2])
        supervisor.request_shutdown()
        return manager

    def signal_group(process, signum):
        signalled.append((process.pid, signum))
        process.returncode = -signum

    supervisor = ContainerSupervisor(
        "/tmp/config.yaml",
        manager_enabled=True,
        popen_factory=popen,
        signal_process_group=signal_group,
    )
    assert supervisor.run() == 128 + signal.SIGTERM
    assert commands == ["repeater.plugins"]
    assert signalled == [(manager.pid, signal.SIGTERM)]


def test_clean_repeater_exit_does_not_hide_failed_ordered_manager_drain():
    manager = FakeProcess(301, [None])
    repeater = FakeProcess(302, [0])
    processes = iter([manager, repeater])

    def signal_group(process, signum):
        if process is manager:
            process.returncode = 1

    supervisor = ContainerSupervisor(
        "/tmp/config.yaml",
        manager_enabled=True,
        popen_factory=lambda *a, **k: next(processes),
        signal_process_group=signal_group,
        stop_plugins_first=True,
    )
    assert supervisor.run() == 1


def test_ordered_shutdown_kills_manager_descendants_before_stopping_repeater():
    manager = FakeProcess(301, [])
    repeater = FakeProcess(302, [0])
    processes = iter([manager, repeater])
    signalled = []

    def signal_group(process, signum):
        signalled.append((process.pid, signum))
        if process is manager and signum == signal.SIGTERM:
            process.returncode = 0

    supervisor = ContainerSupervisor(
        "/tmp/config.yaml",
        manager_enabled=True,
        popen_factory=lambda *_args, **_kwargs: next(processes),
        signal_process_group=signal_group,
        process_group_exists=lambda process: process is manager,
        stop_plugins_first=True,
    )

    assert supervisor.run() == 1
    assert signalled == [
        (manager.pid, signal.SIGTERM),
        (manager.pid, signal.SIGKILL),
        (repeater.pid, signal.SIGTERM),
    ]


def test_clean_repeater_leader_exit_does_not_hide_descendant_cleanup():
    repeater = FakeProcess(302, [0])
    signalled = []

    supervisor = ContainerSupervisor(
        "/tmp/config.yaml",
        manager_enabled=False,
        popen_factory=lambda *_args, **_kwargs: repeater,
        signal_process_group=lambda process, signum: signalled.append(signum),
        process_group_exists=lambda process: process is repeater,
        stop_plugins_first=True,
    )
    assert supervisor.run() == 1
    assert signalled == [signal.SIGTERM, signal.SIGKILL]
