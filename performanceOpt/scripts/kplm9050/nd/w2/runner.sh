#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
sed -e 's/15335424/7667712/g' -e 's/64880640/32440320/g' ../nd.h > nd.h
sed -e 's/15335424/7667712/g' -e 's/64880640/32440320/g' -e 's/head.i4/head.i2/g' ../run.c > run2.c
cd ../../..
bash dyn.sh speed90/nd/w2/run2
