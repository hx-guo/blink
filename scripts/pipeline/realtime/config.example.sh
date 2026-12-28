# Configuration of the real-time pipeline (run.sh). Copy, edit, and pass the copy to run.sh.

BLINK=/path/to/blink/target/release/blink     # built from a clean commit (name refuses dirty builds)
RUN_DIR=/path/to/realtime                     # holds data/ (signals, hours, vet, exposure), catalogs/, logs/
REGISTRY=/path/to/tgf-registry                # git repository: names.csv, detections.csv, history.csv, public_instruments.txt
WEB_DATA=/path/to/site/data                   # local symlink to the newest export; replaced atomically
# Where the website reads its data: rsync target, remote (user@host:/path/) or local; empty: no copy.
# Files are moved into place only after all have arrived (--delay-updates); files no longer exported
# (e.g. events that disappeared) are removed from the target.
DEPLOY=""                                     # e.g. user@webhost:/path/to/site/data/
DEPLOY_SSH="ssh -o BatchMode=yes"             # rsync -e; BatchMode: fail instead of asking for a password
INSTRUMENT=hxmt-he                            # --instrument of blink
SLUG=Insight-HXMT_HE                          # directory name of the instrument under data/
DAYS_BACK=45                                  # days searched again on every run; HE data of 2025-26 arrived up to 34 days late
KEEP_DAYS=14                                  # days of archived catalogs and logs of older runs
# Internal site with every instrument (local symlink to the newest export, never deployed); empty: none
INTERNAL_WEB_DATA=""
# JSON with changes to the instrument's selection constants (blink catalog --selection); empty: built-in values
SELECTION=""
# Only when several instruments share RUN_DIR (see instruments/): a lock, logs, archive and latency
# table of its own. The defaults are RUN_DIR/.run.lock, RUN_DIR/logs, RUN_DIR/archive, RUN_DIR/latency.csv.
#RUN_LOCK=$RUN_DIR/.run.$SLUG.lock
#LOG_DIR=$RUN_DIR/logs/$SLUG
#ARCHIVE=$RUN_DIR/archive/$SLUG
#LATENCY=$RUN_DIR/latency.$SLUG.csv
# Command that receives a report on stdin when names are held for review or a run fails; empty: log only
NOTIFY=""                                     # e.g. 'mail -s "TGF pipeline" someone@example.org'
# Extra flags of `blink name`; only for tests (e.g. --allow-dirty). Leave empty in production.
NAME_EXTRA=""
