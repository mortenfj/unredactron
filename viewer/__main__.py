"""CLI: uv run python -m viewer [--config viewer/local.toml] [--port N] [--bind ADDR] [--dev-insecure-local]

Environment overrides (used by the container): VIEWER_BIND, VIEWER_PORT,
VIEWER_REQUIRE_LOGIN (true/false), VIEWER_ALLOWED_LOGINS and VIEWER_ALLOWED_HOSTS
(comma-separated).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .app import load_config, make_server

DEFAULT_CONFIG = Path(__file__).resolve().parent / "local.toml"


def _csv(v: str) -> list[str]:
    return [x.strip().lower() for x in v.split(",") if x.strip()]


def apply_env(cfg, env) -> None:
    if env.get("VIEWER_BIND"):
        cfg.bind = env["VIEWER_BIND"]
    if env.get("VIEWER_PORT"):
        cfg.port = int(env["VIEWER_PORT"])
    if env.get("VIEWER_REQUIRE_LOGIN"):
        v = env["VIEWER_REQUIRE_LOGIN"].strip().lower()
        if v not in ("true", "false", "1", "0", "yes", "no"):
            raise SystemExit(f"VIEWER_REQUIRE_LOGIN must be true or false, got {v!r}")
        cfg.require_login = v in ("true", "1", "yes")
    if env.get("VIEWER_ALLOWED_LOGINS"):
        cfg.allowed_logins = set(_csv(env["VIEWER_ALLOWED_LOGINS"]))
    if env.get("VIEWER_ALLOWED_HOSTS"):
        cfg.allowed_hosts = tuple(_csv(env["VIEWER_ALLOWED_HOSTS"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m viewer")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--port", type=int, help="override [server].port")
    ap.add_argument("--db", help="override [server].db")
    ap.add_argument("--bind", help="override [server].bind (default 127.0.0.1)")
    ap.add_argument("--dev-insecure-local", action="store_true",
                    help="skip the Tailscale-User-Login check (local testing only)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    apply_env(cfg, os.environ)
    if a.port:
        cfg.port = a.port
    if a.db:
        cfg.db = Path(a.db).resolve()
    if a.bind:
        cfg.bind = a.bind
    cfg.dev_insecure_local = a.dev_insecure_local
    if cfg.dev_insecure_local:
        print("WARNING: --dev-insecure-local: login header check is OFF. Any local process "
              "can read the viewer. Do not run `tailscale serve` against this instance.",
              file=sys.stderr)
    elif not cfg.require_login:
        print("NOTE: [access].require_login = false: no login check. Keep the port reachable "
              "only from trusted machines (tailnet ACLs). Host header check stays on.",
              file=sys.stderr)
    elif not cfg.allowed_logins:
        print(f"refusing to start: no [access].allowed_logins in {a.config} "
              "(copy viewer/local.example.toml to viewer/local.toml)", file=sys.stderr)
        return 2
    srv = make_server(cfg)
    print(f"viewer listening on http://{cfg.bind}:{srv.server_address[1]}/", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
