"""Mask *only* the age signal supplied at steps 16..75. Native timestamps remain true."""
from pathlib import Path
import json, sys
import eval_c
from age_policy import AgeDiffusionPolicy
from run_colab_experiments import atomic_text

def delivered_age(step, real):
    return [1, 0] if 16 <= step < 76 else list(real)

def main():
    original = AgeDiffusionPolicy.set_camera_ages
    log = []
    def supply(self, ages):
        t = len(log)
        real = [int(n) for n in ages[0, :, 0].tolist()]
        used = delivered_age(t, real)
        log.append({'step': t, 'true': real, 'delivered': used})
        return original(self, ages.new_tensor(used).reshape_as(ages))
    AgeDiffusionPolicy.set_camera_ages = supply
    try:
        eval_c.main()
    finally:
        AgeDiffusionPolicy.set_camera_ages = original
    root = Path(next(s.split('=',1)[1] for s in sys.argv if s.startswith('--output_dir=')))
    # eval_c recorded the wrapper's native acquisition ages before the intervention.
    (root/'age_input_trace.jsonl').rename(root/'native_acquisition_trace.jsonl')
    (root/'age_conditioning.json').rename(root/'native_acquisition_config.json')
    atomic_text(root/'delivered_age_trace.jsonl',''.join(json.dumps(r)+'\n' for r in log))
if __name__=='__main__':
    main()
