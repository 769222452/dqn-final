#!/usr/bin/env bash
set -e
date -Is
scontrol show node m3ca0503 | grep -E 'NodeName=|CPUAlloc=|RealMemory=|AllocMem=|State=' | head -8
scontrol show job 39285616 | grep -E 'JobState=|Reason=|ReqNodeList=|ReqTRES=|StartTime=' | head -8
