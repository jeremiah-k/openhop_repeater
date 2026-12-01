"""CLI entry for the openHop plugin manager process.

Usage:
  openhop-plugin-manager --config /etc/openhop_repeater/config.yaml
  python -m repeater.plugins --plugins-root /var/lib/openhop_repeater/plugins
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path
from typing import Any, Optional

from .ipc import PluginIPCServer
from .manager import PluginManager
from .runtime import PluginRuntime
from .shutdown_policy import (
    MANAGER_STOP_TIMEOUT_ENV,
    STOP_TIMEOUT_ENV,
    advertised_stop_timeout_seconds,
    check_container_budget,
    check_stop_grant,
    effective_stop_budget,
    granted_manager_stop_timeout_seconds,
    managed_shutdown_configured,
    required_container_timeout,
    shutdown_policy,
)
from .storage import (
    PluginStorage,
    resolve_catalogue_url,
    resolve_plugin_socket_path,
    resolve_plugins_root,
)


def _load_config(config_path: Optional[str]) -> dict[str, Any]:
    if not config_path:
        return {}
    try:
        from repeater.config import load_config

        return load_config(config_path)
    except Exception:
        # Fall back to raw YAML if full load_config has radio side-effects
        import yaml

        path = Path(config_path)
        if not path.is_file():
            return {}
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return data if isinstance(data, dict) else {}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="openHop plugin manager")
    p.add_argument("--config", default=None, help="Path to Repeater config.yaml")
    p.add_argument(
        "--plugins-root",
        default=None,
        help="Override plugin install root (default: {storage_dir}/plugins)",
    )
    p.add_argument(
        "--socket",
        default=None,
        help="Unix domain socket path (default: {storage_dir}/plugin-manager.sock)",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (default: INFO)",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("PluginManagerMain")

    config = _load_config(args.config)
    plugins_cfg = config.get("plugins") if isinstance(config.get("plugins"), dict) else {}
    if plugins_cfg.get("enabled") is False:
        logger.error("plugins.enabled is false in config; refusing to start")
        return 2

    if args.plugins_root:
        plugins_root = Path(args.plugins_root).expanduser().resolve()
    else:
        plugins_root = resolve_plugins_root(config)

    if args.socket:
        socket_path = Path(args.socket).expanduser().resolve()
    else:
        socket_path = resolve_plugin_socket_path(config)

    try:
        policy = shutdown_policy(config)
    except ValueError as exc:
        logger.error("Invalid plugin shutdown policy: %s", exc)
        return 2
    storage = PluginStorage(plugins_root)
    runtime = PluginRuntime(storage, stop_timeout=policy.stop_timeout_seconds)
    # The deployment owns the outer deadline; the manager may not spend more
    # on the drain than the deadline it is actually granted.
    manager_grant = granted_manager_stop_timeout_seconds()
    granted = manager_grant
    if granted is None:
        granted = advertised_stop_timeout_seconds()
    managed_shutdown = managed_shutdown_configured(config)
    manager = PluginManager(
        storage,
        runtime,
        catalogue_url=resolve_catalogue_url(config),
        shutdown_policy=policy if managed_shutdown else None,
        granted_stop_seconds=granted,
    )
    server = PluginIPCServer(socket_path, manager)
    if managed_shutdown:
        # The manager drains the enabled service plugins sequentially and then
        # exits; the deployment must allow for that drain.
        enabled_count = len(storage.list_enabled_service_plugin_ids())
        check_stop_grant(
            required_container_timeout(enabled_count, policy.stop_timeout_seconds),
            granted,
            scope="plugin manager drain",
            variable=MANAGER_STOP_TIMEOUT_ENV if manager_grant is not None else STOP_TIMEOUT_ENV,
        )
        # The enabled count changes before shutdown, so an underfunded
        # container wait is reported rather than refused.
        check_container_budget(policy, enabled_count)

    drain_deadline: float | None = None
    stop_requested = False

    def _handle_signal(signum, frame):  # noqa: ARG001
        nonlocal drain_deadline, stop_requested
        if stop_requested:
            return
        stop_requested = True
        if managed_shutdown:
            drain_deadline = time.monotonic() + effective_stop_budget(policy, granted)
            runtime.begin_shutdown(deadline=drain_deadline)
        logger.info("Signal %s received, shutting down", signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except (OSError, ValueError) as exc:
            logger.debug("Could not register signal %s: %s", sig, exc)

    logger.info("Plugin root: %s", plugins_root)
    logger.info("IPC socket: %s", socket_path)
    drained = False
    try:
        if not stop_requested:
            manager.start()
        if not stop_requested:
            server.start()
        while not stop_requested:
            time.sleep(0.5)
    finally:
        if managed_shutdown and drain_deadline is None:
            drain_deadline = time.monotonic() + effective_stop_budget(policy, granted)
        if managed_shutdown:
            runtime.begin_shutdown(deadline=drain_deadline)
        logger.info("Stopping plugin manager")
        try:
            server.stop(deadline=drain_deadline)
        except Exception as exc:
            logger.debug("IPC stop: %s", exc)
        drained = manager.stop_all(deadline=drain_deadline)

    return 0 if drained else 1


if __name__ == "__main__":
    sys.exit(main())
