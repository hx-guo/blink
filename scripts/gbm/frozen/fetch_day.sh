#!/bin/bash
# Fetch the BGO hourly TTE and the poshist of one day after the end of the mirror from HEASARC.
#   fetch_day.sh YYYY-MM-DD DEST   -> DEST/YYYY/MM/DD/current (a layout the reader knows)
# Runs where there is internet (lxlogin): 4 streams, 1.0-1.7 GB and about 50 files a day.
d=$1; dir=$2/${d//-//}/current; y=${d:2:2}${d:5:2}${d:8:2}
url=https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/daily/${d//-//}/current/
mkdir -p "$dir" && cd "$dir" || exit 1
# highest version of every file; 2 x 24 TTE + 1 poshist
curl -sf -m 60 "$url" | grep -oE "glg_(tte_b[01]_${y}_[0-9]{2}z|poshist_all_${y})_v[0-9]{2}\.fit(\.gz)?" | sort -u |
  awk '{k=$0; sub(/_v[0-9][0-9].*/,"",k); last[k]=$0} END{for(k in last) print last[k]}' | sort > list
[ "$(wc -l < list)" -eq 49 ] || echo "$d: $(wc -l < list) of 49 files on the server" >&2
xargs -P 4 -I{} sh -c '[ -f {} ] || { curl -sf --retry 3 -m 900 -o {}.part "$0{}" && mv {}.part {}; }' "$url" < list
n=$(ls | grep -c '\.fit'); [ "$n" -eq "$(wc -l < list)" ] && [ "$n" -gt 0 ] && rm list && echo "$d: $n files, $(du -sm . | cut -f1) MB"
