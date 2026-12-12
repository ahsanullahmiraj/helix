#!/usr/bin/env bash
# Extra E3: download the mouse cisTarget files (mm10, motif collection v10) for pySCENIC
# into data/scenic/db/. Waits for resources.aertslab.org if it is unreachable (checks
# every INTERVAL seconds, up to MAX_HOURS) and resumes partial downloads.
#
#   bash scripts/scenic/fetch_cistarget.sh            # INTERVAL=900 MAX_HOURS=12 by default
# One curl connection ran at about 50 KB/s on Nov 17; aria2c -x16 -s16 on the same URLs
# took about 30 min for all files.
set -u
cd "$(dirname "$0")/../.." || exit 1
DB=data/scenic/db
mkdir -p "$DB"
BASE=https://resources.aertslab.org/cistarget
FILES=(
  "databases/mus_musculus/mm10/refseq_r80/mc_v10_clust/gene_based/mm10_10kbp_up_10kbp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather"
  "databases/mus_musculus/mm10/refseq_r80/mc_v10_clust/gene_based/mm10_500bp_up_100bp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather"
  "motif2tf/motifs-v10nr_clust-nr.mgi-m0.001-o0.0.tbl"
  "tf_lists/allTFs_mm.txt"
)
INTERVAL=${INTERVAL:-900}
MAX_HOURS=${MAX_HOURS:-12}
deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))

until curl -s -m 30 -o /dev/null -r 0-0 "$BASE/${FILES[3]}"; do
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "$(date +%H:%M) server still unreachable after ${MAX_HOURS} h; giving up"
    exit 2
  fi
  echo "$(date +%H:%M) resources.aertslab.org unreachable; next try in ${INTERVAL} s"
  sleep "$INTERVAL"
done
echo "$(date +%H:%M) server reachable; downloading"

for f in "${FILES[@]}"; do
  name=$(basename "$f")
  for attempt in 1 2 3 4 5; do
    if curl -sS -f -L -C - --retry 3 -o "$DB/$name" "$BASE/$f"; then
      echo "$(date +%H:%M) ok $name $(du -h "$DB/$name" | cut -f1)"
      break
    fi
    echo "$(date +%H:%M) $name failed (attempt $attempt); resuming in 60 s"
    sleep 60
  done
done
# each ranking database has a <file>.sha1sum.txt next to it on the server
for f in "${FILES[@]:0:2}"; do
  name=$(basename "$f")
  if curl -s -f -m 60 -o "$DB/$name.sha1sum.txt" "$BASE/$f.sha1sum.txt"; then
    (cd "$DB" && sha1sum -c "$name.sha1sum.txt")
  else
    echo "no checksum found for $name; file not verified"
  fi
done
