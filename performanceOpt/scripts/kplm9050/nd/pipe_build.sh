#!/usr/bin/env bash
# Build only missing candidates, in sequence, from this private 9050 kit.
set -eo pipefail
cd "$(dirname "$0")"
source ./env.sh
for variant in "$@"; do
  graph=${variant%trace}
  mode=2
  if [[ $graph != "$variant" ]]; then mode=3; fi
  head=head_pick.cpp
  case "$graph" in
    kpspec) src=cube_spec.cpp ;;
    kpwide) src=cube_wide.cpp ;;
    kppipe) src=cube_pipeline.cpp ;;
    kphead) src=cube_static.cpp; head=head_pipeline.cpp ;;
    kpboth) src=cube_pipeline.cpp; head=head_pipeline.cpp ;;
    kpwidehead) src=cube_wide.cpp; head=head_pipeline.cpp ;;
    *) echo "Unknown variant $variant" >&2; exit 2 ;;
  esac
  echo "build $variant $src $mode $head"
  if [[ ! -e "$work/$variant.omc" ]]; then
    bash variant.sh "$variant" 28 "$src" 4 0 1 0 "$mode" 1 "$head"
  fi
  (
    cd "$work"
    sha256sum -c "$variant.ok"
    grep -q "partition type NPU:1, CPU:0, GPU:0, ISP:0" "$variant.log"
  )
done
