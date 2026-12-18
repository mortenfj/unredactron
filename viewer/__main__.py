"""CLI: uv run python -m viewer [--config viewer/local.toml] [--port N] [--dev-insecure-local]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .app import HOST, load_config, make_server

DEFAULT_CONFIG = Path(__file__).resolve().parent / "local.toml"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m viewer")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--port", type=int, help="override [server].port")
    ap.add_argument("--db", help="override [server].db")
    ap.add_argument("--dev-insecure-local", action="store_true",
                    help="skip the Tailscale-User-Login check (local testing only)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.port:
        cfg.port = a.port
    if a.db:
        cfg.db = Path(a.db).resolve()
    cfg.dev_insecure_local = a.dev_insecure_local
    if cfg.dev_insecure_local:
        print("WARNING: --dev-insecure-local: login header check is OFF. Any local process "
              "can read the viewer. Do not run `tailscale serve` against this instance.",
              file=sys.stderr)
    elif not cfg.allowed_logins:
        print(f"refusing to start: no [access].allowed_logins in {a.config} "
              "(copy viewer/local.example.toml to viewer/local.toml)", file=sys.stderr)
        return 2
    srv = make_server(cfg)
    print(f"viewer listening on http://{HOST}:{srv.server_address[1]}/", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
