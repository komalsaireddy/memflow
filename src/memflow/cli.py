import argparse
import json
from .cache import CacheConfig, estimate_kv_bytes
from .hardware import discover_hardware


def main() -> None:
    parser = argparse.ArgumentParser(prog="memflow")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hardware", help="show detected local resources")
    size = sub.add_parser("estimate-cache", help="calculate standard KV-cache bytes")
    size.add_argument("--layers", type=int, required=True)
    size.add_argument("--kv-heads", type=int, required=True)
    size.add_argument("--head-dim", type=int, required=True)
    size.add_argument("--tokens", type=int, required=True)
    size.add_argument("--batch-size", type=int, default=1)
    size.add_argument("--bytes-per-element", type=int, default=2)
    sub.add_parser("serve", help="run the localhost API")
    args = parser.parse_args()
    if args.command == "hardware":
        output = discover_hardware()
    elif args.command == "estimate-cache":
        conf = CacheConfig(args.layers, args.kv_heads, args.head_dim, args.bytes_per_element)
        output = {"estimated_kv_bytes": estimate_kv_bytes(conf, args.tokens, args.batch_size),
                  "measured": False, "includes": "keys and values; uniform decoder layers"}
    else:
        try:
            import uvicorn
            uvicorn.run("memflow.api:app", host="127.0.0.1", port=8000)
        except ImportError as exc:
            raise SystemExit("Install with pip install -e '.[api]' to run the API") from exc
        return
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
