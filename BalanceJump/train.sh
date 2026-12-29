#!/usr/bin/env bash
# Route to the independent training stages without touching deployed weights.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-help}" in
    base)  exec bash training/base/server.sh scratch ;;
    level) exec bash training/level/retrain.sh ;;
    jump)  exec bash training/jump/train_jump.sh ;;
    pd)    exec bash train_pd.sh ;;
    turn)  exec bash train_turn.sh ;;
    terrain) exec bash train_terrain.sh ;;
    arena) shift; exec bash train_arena.sh "$@" ;;
    recovery) exec bash train_response.sh ;;
    help|-h|--help)
        printf '%s\n' 'SeriesLegRobot · Staged PPO Training' \
            'bash train.sh base     Basic balance, drive, initial jump & curb' \
            'bash train.sh level    Curb classifier, support, tuck, rise & roll' \
            'bash train.sh jump     Crouch, extend, land & reverse jump' \
            'bash train.sh pd       PPO + PD jump & fast-roll refinement' \
            'bash train.sh turn     Drive turn, pivot spin & brake' \
            'bash train.sh terrain  Multi-terrain drive, diff curb, roll & drop' \
            'bash train.sh arena    Differential PPO finetuning on 5 2D arenas' \
            'bash train.sh recovery Impact response, action choice & landing stability'
        ;;
    *) echo "Unknown stage. Run bash train.sh --help" >&2; exit 2 ;;
esac
