#!/usr/bin/env bash
set -eu
src=${1:?provide a local Nebula Git checkout}
out=${2:?provide an output directory for the isolated build}
here=$(cd -- "$(dirname -- "$0")" && pwd)
pin=0628e3fcb5681131b84f35f14a6c10ce733ecdff
mkdir -p "$out"
git -C "$src" show "$pin:crates/nebula-core/src/policy.rs" > "$out/policy.rs"
(cd "$out" && echo 'caba5a2f78cf88467eba69a04308e641998a28fedbb0b526b05c17df9fd647f3  policy.rs' | sha256sum -c -)
cp "$here/bridge.rs" "$out/bridge.rs"
rustc --edition=2021 -A dead_code --test "$out/bridge.rs" -o "$out/tests"
"$out/tests" transfer_locality
"$out/tests" locality_home
rustc --edition=2021 -A dead_code -O --crate-type cdylib "$out/bridge.rs" -o "$out/libtransfer.so"
