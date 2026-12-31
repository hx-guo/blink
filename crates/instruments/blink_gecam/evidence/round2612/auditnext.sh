#!/bin/bash
# after the audit of auditfiles.py: poscheck.py, then the list of the hours to search again (queued if <= 150 CPU hours). Detached; gives up after 12 h.
cd /scratchfs2/gecam/guohx/round2612/gecam
for i in $(seq 144); do grep -q AUDIT_END logs/audit1.out && break; sleep 300; done; grep -q AUDIT_END logs/audit1.out || { echo "audit not finished"; exit 1; }
./py.sh auditsum.py ana/audit1.csv; ./py.sh poscheck.py ana/audit1.csv ana/poscheck1.csv 4 && grep -q "" ana/poscheck1.csv && ./py.sh mkfilererun.py ana/audit1.csv ana/poscheck1.csv queue; echo AUDITNEXT_END
