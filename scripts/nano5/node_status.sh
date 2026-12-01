#!/usr/bin/env bash
# Runs ON THE LOGIN NODE; uses only Slurm queries (no job, no SU).
# Shows how busy each GPU node of the dev partition is right now.
#   bash scripts/nano5/node_status.sh
echo "== partition dev: node state, CPUs (alloc/idle/other/total), CPU load, GPUs"
sinfo -p dev -N -o "%-10N %-10T %-16C %-8O %G" 2>/dev/null | sort -u
echo
echo "== GPUs allocated per node (AllocTRES) and CPU load"
for n in $(sinfo -p dev -h -N -o "%N" | sort -u); do
  scontrol show node "$n" 2>/dev/null | tr ' ' '\n' | \
    grep -E '^(NodeName|CPULoad|CPUAlloc|AllocTRES|State)=' | tr '\n' ' '; echo
done
echo
echo "== running jobs in dev (user, node, GPUs, elapsed)"
squeue -p dev -t R -o "%-10u %-10N %-6b %-10M %j" 2>/dev/null | head -40
