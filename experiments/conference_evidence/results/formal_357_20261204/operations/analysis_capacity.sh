#!/usr/bin/env bash
set -e
date -Is
sinfo -N -p v6_384 -o '%N|%t|%C|%m' | grep -E 'NODELIST|m3ca0403|m3ca0702|m3ca0503'
squeue -w m3ca0403,m3ca0702,m3ca0503 -o '%i|%j|%T|%C|%R' | head -25
scontrol show job 39284424 | grep -E 'JobState=|Reason=|ReqNodeList=|NodeList=|NumCPUs=|StartTime=' | head -10
