#!/bin/sh
# Destroy instance <id> at <deadline_epoch> no matter what else died. Runs on the Mac, outside the VM:
#   nohup caffeinate -i sh scripts/vast_deadman.sh <id> <deadline_epoch> > /tmp/deadman.log 2>&1 &
# A failed or timed-out listing reads "unknown", never "gone"; "gone" needs 3 clean listings after the
# instance was seen once (a new instance is briefly unlisted). Port of ZaloAI gpu/safety/deadman.sh.
set -u
ID=${1:?instance id} DL=${2:?deadline epoch}
state() {
	timeout 60 vastai show instances --raw 2>/dev/null </dev/null |
		jq -er --argjson id "$ID" '[.[] | select(.id == $id)] | if length == 0 then "gone" else (.[0].actual_status // "listed") end' 2>/dev/null ||
		echo unknown
}
seen="" gone=0
echo "$(date '+%T') armed: $ID, destroy at $(date -r "$DL" '+%T')"
while :; do
	st=$(state)
	echo "$(date '+%T') $ID: $st"
	case $st in
	gone) [ -n "$seen" ] && gone=$((gone + 1)) && [ "$gone" -ge 3 ] && echo "gone; deadman done" && exit 0 ;;
	unknown) ;;
	*) seen=1 gone=0 ;;
	esac
	[ "$(date +%s)" -ge "$DL" ] && [ "$st" != gone ] && timeout 60 vastai destroy instance "$ID" -y </dev/null
	sleep 300
done
