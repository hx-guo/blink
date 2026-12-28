#!/bin/bash
# farm wrapper: KIT_DIR BLINK RUN_DIR PROCID
export REGRESS_HOME=$1
exec bash "$1/regress.sh" day "$2" "$3" "$4"
