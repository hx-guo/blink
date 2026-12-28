# Shared part of the per-instrument configurations: one RUN_DIR and one name registry for all, and a
# lock, logs, archive and latency table for each instrument, so that they can run side by side.
# Sourced by the files next to it, after INSTRUMENT and SLUG are set.
#
# The site paths come from site.sh in this directory (copy site.example.sh; not in git).
source "$(dirname "${BASH_SOURCE[0]}")/${SITE_CONFIG:-site.sh}"
REGISTRY=${REGISTRY:-$RUN_DIR/registry}
WEB_DATA=${WEB_DATA:-$RUN_DIR/site/data}
INTERNAL_WEB_DATA=${INTERNAL_WEB_DATA:-$RUN_DIR/site-internal/data}
DAYS_BACK=${DAYS_BACK:-45}
KEEP_DAYS=${KEEP_DAYS:-14}
SELECTION=${SELECTION:-}
NOTIFY=${NOTIFY:-}
NAME_EXTRA=${NAME_EXTRA:-}
RUN_LOCK=$RUN_DIR/.run.$SLUG.lock
LOG_DIR=$RUN_DIR/logs/$SLUG
ARCHIVE=$RUN_DIR/archive/$SLUG
LATENCY=$RUN_DIR/latency.$SLUG.csv
