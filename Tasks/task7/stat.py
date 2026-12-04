import json
import pandas as pd
from pathlib import Path

dirs = [
    'runs/fsdp2_n4',
    'runs/fsdp2_overlap_n4',
    'runs/mine_n4',
    'runs/mine_overlap_n4',
    'runs/mine_overlap_n8',
]


# Таблица по пяти прогонам: время шага (медиана step_s из metrics.jsonl без первого шага), 
# память на ранг (mem_gb: пиковый RSS процесса), расхождение loss и нормы градиента с эталоном в 
# шагах 1–40 и с FSDP2 при том же N (tools/compare.py). Почему на одном CPU FSDP не ускоряет шаг
# по сравнению с одним процессом?
for dir in dirs:
    path = Path(dir) / "metrics.jsonl"
    with open(path, encoding="utf-8") as f:
        next(f, None)
        df = pd.read_json(f, lines=True)
        print(f'{path}, медианное время: {df['step_s'].median():.3f}; пиковое потребление: {df['mem_gb'].max():.3f}')


# runs/fsdp2_n4/metrics.jsonl, медианное время: 1.997; пиковое потребление: 1.290 steps 1-40: max relative difference: loss 1.5e-07, grad_norm 2.9e-07
# runs/fsdp2_overlap_n4/metrics.jsonl, медианное время: 1.967; пиковое потребление: 1.277 steps 1-40: max relative difference: loss 1.5e-07, grad_norm 2.9e-07
# runs/mine_n4/metrics.jsonl, медианное время: 3.320; пиковое потребление: 1.366 steps 1-40: max relative difference: loss 1.5e-07, grad_norm 2.9e-07
# runs/mine_overlap_n4/metrics.jsonl, медианное время: 2.622; пиковое потребление: 1.381 steps 1-40: max relative difference: loss 1.5e-07, grad_norm 2.9e-07
# runs/mine_overlap_n8/metrics.jsonl, медианное время: 4.235; пиковое потребление: 1.164 steps 1-40: max relative difference: loss 1.5e-07, grad_norm 7.9e-07

# runs/mine_n4 runs/fsdp2_n4 steps 1-40: max relative difference: loss 0.0e+00, grad_norm 0.0e+00
# runs/mine_overlap_n4 runs/fsdp2_overlap_n4 steps 1-40: max relative difference: loss 0.0e+00, grad_norm 0.0e+00