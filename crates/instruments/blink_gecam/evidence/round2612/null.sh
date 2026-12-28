#!/bin/bash
# Pure-Poisson null with the search's own code and configuration. usage: null.sh <src.tgz>
# rates (Hz) cover the 5-75 % range of the GECAM-B/C cluster rates; 24 independent seeds per rate
R=/scratchfs2/gecam/guohx/round2612/gecam
export CARGO_HOME=/scratchfs2/gecam/guohx/.cargo RUSTUP_HOME=/scratchfs2/gecam/guohx/.rustup
export PATH=$CARGO_HOME/bin:$PATH CC=/usr/bin/gcc CXX=/usr/bin/g++
L=$(mktemp -d ${_CONDOR_SCRATCH_DIR:-/tmp}/gn.XXXX); trap 'rm -rf $L' EXIT
mkdir $L/src && tar xzf $1 -C $L/src && cd $L/src || exit 1
[ -d crates/core/blink_algorithms/examples ] || exit 2
CARGO_TARGET_DIR=$L/target cargo build --release --offline -p blink_algorithms --example poisson_null -j 8 2>&1 | tail -1
X=$L/target/release/examples/poisson_null
for r in 20000 40000; do h=2; [ $r = 40000 ] && h=1
  T=$(date +%s); seq 0 23 | xargs -P 8 -I{} sh -c "$X $r $h \$(( $r*1000 + {}*100 )) 2>/dev/null | tail -n +2 > $L/n_$r.{}"
  cat $L/n_$r.* | awk -F, -v r=$r -v H=$((24*h)) '{for(k=-6;k<=1;k++) if($6<=10^k) n[k]++} END{printf "rate %d Hz, %d h:",r,H; for(k=-4;k<=1;k++) printf "  N(fa<=1e%d)=%d (x%.0f)",k,n[k],n[k]/(10^k*H/8766.); print ""}'
  echo "  $(( $(date +%s)-T )) s"
done
echo NULL_DONE
