#!/bin/bash

set -eu
set -o pipefail

data_root="../data"

. ../../_common/parse_options.sh || exit 1;

librispeech_root="${data_root}/LibriSpeech"
wham_noise_root="${data_root}/wham_noise"

audyn-download-librimix \
root="${data_root}" \
librispeech_root="${librispeech_root}" \
wham_noise_root="${wham_noise_root}"
