#!/usr/bin/env bash
# TinyASR-ne-en-cs-v3 calls its Nepali-only mode ne-Deva. Keep the same Rust decoder.
set -eu
exec tools/tinyasr-eval/target/release/tinyasr-eval "$1" "$2" ne-Deva "${@:4}"
