# Where the pipeline of all instruments runs. Copy to site.sh and edit.
BLINK=/path/to/blink                          # built from a clean commit
RUN_DIR=/path/to/realtime                     # data/, catalogs/, web/, logs/<slug>/ of every instrument
REGISTRY=$RUN_DIR/registry                    # git repository; only public_instruments.txt decides what is public
WEB_DATA=$RUN_DIR/site/data                   # public instruments only
INTERNAL_WEB_DATA=$RUN_DIR/site-internal/data # every instrument, never copied anywhere
DEPLOY=""                                     # copies the public export only
