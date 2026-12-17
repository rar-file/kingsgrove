set -e
V1=runs/main/gen_0023.pt; D=runs/v2_probe; mkdir -p $D
python -u sunder/v2/student.py --size 384x8 --minutes 60 --out $D/384x8.pt
python -u sunder/v2/duel.py $D/384x8.pt 64 $V1 64 400
python -u sunder/v2/duel.py $D/384x8.pt 115 $V1 800 200
