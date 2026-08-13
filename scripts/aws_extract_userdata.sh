#!/bin/bash
# User-data for the one-time CPU feature-extraction run (6600 records, 1.36 TB EDF
# read co-located with S3). Installs deps, pulls code, runs extract_all_aws.py,
# uploads the tiny feature table, writes a DONE/FAIL marker, self-terminates.
# All output -> /var/log/cloud-init-output.log (readable via SSM if it fails).
set -x
exec > >(tee /var/log/extract.log) 2>&1
CODE_BUCKET=sleep-ml-code
DATA_BUCKET=sleep-ml-data-large
PREFIX=extract
WORKERS=36

# Dead-man switch: hard-terminate after 5h no matter what (cost cap).
shutdown -h +300 &

fail() { echo "EXTRACT_FAIL: $1"; echo "$1" | aws s3 cp - s3://$CODE_BUCKET/$PREFIX/FAIL.txt; shutdown -h now; exit 1; }

dnf install -y python3.11 python3.11-pip unzip >/dev/null 2>&1 || fail "dnf install"
python3.11 -m pip install --quiet numpy pandas scipy scikit-learn mne edfio pyarrow || fail "pip install"

cd /root
aws s3 cp s3://$CODE_BUCKET/$PREFIX/code.zip code.zip || fail "code download"
unzip -q code.zip -d code || fail "unzip"
cd code

python3.11 scripts/extract_all_aws.py --bucket $DATA_BUCKET \
    --out /root/features_master.parquet --workers $WORKERS || fail "extraction"

aws s3 cp /root/features_master.parquet s3://$CODE_BUCKET/$PREFIX/features_master.parquet || fail "upload"
aws s3 cp /var/log/extract.log s3://$CODE_BUCKET/$PREFIX/extract.log
echo "OK $(date -u)" | aws s3 cp - s3://$CODE_BUCKET/$PREFIX/DONE.txt
shutdown -h now
