#!/usr/bin/env bash
# Downloads the Give Me Some Credit data into data/ (requires ~/.kaggle/kaggle.json).
# Either the competition (accept its rules on kaggle.com first) or the public dataset mirror works.
set -euo pipefail
cd "$(dirname "$0")/../data"
kaggle competitions download -c GiveMeSomeCredit 2>/dev/null \
  || kaggle datasets download -d brycecf/give-me-some-credit-dataset
unzip -o -q ./*.zip && rm -f ./*.zip
ls -l
