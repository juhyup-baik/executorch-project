"""stdin을 그대로 stdout으로 넘기며 read마다 시각을 남긴다. tok_time.sh가 부른다."""
import os, sys, time
with open(sys.argv[1], 'w') as rec:
    while True:
        b = os.read(0, 65536)
        if not b:
            break
        t = time.time_ns()
        os.write(1, b)
        rec.write(f'{t}\t{len(b)}\n')
