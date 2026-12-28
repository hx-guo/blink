#!/bin/bash
# build, test, then: search+exposure+vet on GRID-03B days with A/mid candidates, search+vet on prefiltered GRID-11B
R=/scratchfs2/gecam/guohx/round2612/grid
export CARGO_HOME=/scratchfs2/gecam/guohx/.cargo RUSTUP_HOME=/scratchfs2/gecam/guohx/.rustup CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH=$CARGO_HOME/bin:$PATH
T=$(mktemp -d /tmp/gridv23.XXXX) || exit 1; trap "rm -rf $T" EXIT
{ cd $T && tar xzf $R/src_v23.tgz; export CARGO_TARGET_DIR=$T/target
  cargo build --release --offline -p blink -j 8 2>&1 | grep -E '^(error|warning)' -A6; echo "BUILD_EXIT=${PIPESTATUS[0]}"
  cargo test --release --offline -p blink_grid -p blink_algorithms -p blink_core -j 8 2>&1 | grep 'test result'; echo "TEST_EXIT=${PIPESTATUS[0]}"
  cp target/release/blink $R/blink_v23; md5sum $R/blink_v23; B=$T/target/release/blink
  mkdir $T/b11 && cd $T/b11; export GRID_DAILY_ARCHIVE=$T/arch
  tar xf $R/packF.tar; for f in packF/*.npz; do d=$(basename $f .npz); D=${d:0:4}-${d:4:2}-${d:6:2}
    /scratchfs2/gecam/guohx/venv/bin/python $R/unpack.py $f $T/arch GRID-11B >/dev/null; $B search $D $D --instrument grid11b </dev/null 2>&1 | grep -i error; $B vet $D $D --instrument grid11b --max-fa 20 </dev/null 2>&1 | tail -1; rm -rf $T/arch; done
  rm -rf packF; tar czf $R/out/v23_11b.tgz data
  mkdir $T/a && cd $T/a; while read d; do for c in search exposure; do $B $c $d $d --instrument grid03b </dev/null 2>&1 | tail -1; done; $B vet $d $d --instrument grid03b --max-fa 20 </dev/null 2>&1 | tail -1; done < $R/Adays.txt
  tar czf $R/out/v23_03b.tgz data; echo ALLDONE; } > $R/logs/v23.txt 2>&1
