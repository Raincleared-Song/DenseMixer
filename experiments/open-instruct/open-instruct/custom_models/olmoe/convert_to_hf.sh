set -ex

ori_pwd=$(pwd)

cd /home/test/test06/DenseMixer/experiments/open-instruct/open-instruct

python custom_models/olmoe/convert_to_hf.py --model_path $1

cd $ori_pwd
