"""One paired, inference-only ablation for the original C checkpoint."""
import csv, io, json, os, shutil, sys, tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import run_colab_experiments as ctl
from run_c_experiments import audit_c, cache_checkpoint
from eval_hidden import delivered_age

def run(assets, source, out, work):
    hs=Path(__file__).resolve().parent
    evaluation=source/'evaluation'
    original=json.loads((evaluation/'experiment.json').read_text())
    spec=original['specification']
    fp=original['experiment_hash']
    runtime=ctl.runtime_info('cuda')
    if (ctl.digest_object(spec)!=fp or 'T4' not in runtime['gpu'] or
        any(runtime.get(k)!=v for k,v in spec['runtime'].items() if k!='python_full')):
        raise RuntimeError('Original evaluation and current environment must match (including GPU).')
    ck=source/'C_pretrained_model'
    for path,key in [('model.safetensors','weights_sha256'),('config.json','effective_config_sha256'),('age_config.json','age_config_sha256')]:
        if ctl.digest_file(ck/path)!=spec[key]: raise ValueError('Checkpoint mismatch: '+path)
    for name in ('eval_c.py','age_policy.py'):
        if ctl.digest_file(hs/name)!=spec['code'][name]: raise ValueError('Original C code mismatch: '+name)
    model=cache_checkpoint(ck,work/'model')
    seeds=list(range(2000,2050)); refs={}
    for seed in seeds:
        with ZipFile(evaluation/'episodes'/'C_fixed60'/f'seed_{seed}.zip') as z:
            marker=json.loads(z.read('completed.json'))
            if marker['experiment_hash']!=fp: raise ValueError('Mismatched source episode')
            stats,trace=audit_c(z.read,'fixed60',seed)
            if marker['stats']!=stats: raise ValueError('Reference stats differ')
            refs[seed]=(stats,trace)
    if spec['weights_sha256'] == '898db023e790ec4fb765d2c62ade07e6d70f988b1fed6148e4f326c3767ada1c' and sum(v[0]['success'] for v in refs.values()) != 25:
        raise ValueError('Unexpected historical baseline total')
    repo=assets/'lerobot_repo'
    ab=json.loads((evaluation/'ab_reference_experiment.json').read_text())
    if ctl.digest_object(ab['specification'])!=spec['baseline_experiment_hash']:raise ValueError('A/B protocol fingerprint differs')
    files=json.loads((assets/'assets_manifest.json').read_text())['files']
    if files!=ab['specification']['source_files']:raise ValueError('Different LeRobot export')
    for name in ('run_fixed_outage.py','support/eval_frame_loss.py','support/run_deterministic.py'):
        if ctl.digest_file(hs/name)!=ab['specification']['helper_hashes'][name]:raise ValueError('Different outage or sampling code: '+name)
    signature={'source':fp,'model':spec['weights_sha256'],'condition':'nominal_ages_at_steps_16_to_75_v1','seeds':seeds,
      'runtime':spec['runtime'],'code':{n:ctl.digest_file(hs/n) for n in ['run_hidden.py','eval_hidden.py','eval_c.py','age_policy.py','run_colab_experiments.py','run_c_experiments.py']}}
    fingerprint=ctl.digest_object(signature)
    out.mkdir(exist_ok=True,parents=True)
    sig=out/'spec.json'
    if sig.exists() and json.loads(sig.read_text())!=signature: raise ValueError('Different experiment exists in destination')
    ctl.atomic_text(sig,json.dumps(signature,indent=2))
    results={}; truth={s:v[0] for s,v in refs.items()}; rows=[]
    for j,seed in enumerate(seeds):
        archive=out/'episodes'/f'seed_{seed}.zip'
        def audit(read):
            st,tr=ctl.audit_result(read,'C','fixed60',seed)
            ar=[json.loads(l) for l in read('delivered_age_trace.jsonl').splitlines()]
            if len(ar)!=len(tr) or len(tr)<16: raise ValueError('Invalid trace length')
            for t,(r,a) in enumerate(zip(tr,ar)):
                if a!={'step':t,'true':r['history_image_ages'],'delivered':delivered_age(t,r['history_image_ages'])}:raise ValueError('Age intervention mismatch')
            ctl.check_pre_outage(refs[seed][1],tr,'C',seed)
            return st
        if archive.is_file():
            with ZipFile(archive) as z:
                m=json.loads(z.read('completed.json'))
                if m['experiment_hash']!=fingerprint or m['stats']!=audit(z.read):raise ValueError('Invalid saved episode')
                st=m['stats']
        else:
            print(f'[{j+1}/50] C hidden age, seed {seed}',flush=True)
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                d=Path(tmp)/'eval'
                cmd=[sys.executable,str(hs/'eval_hidden.py'),'--condition=fixed','--outage-start=16','--outage-length=60',
                     '--policy.path='+str(model),'--env.type=pusht','--env.episode_length=300','--eval.n_episodes=1',
                     '--eval.batch_size=1','--eval.use_async_envs=false','--device=cuda','--use_amp=false',f'--seed={seed}','--output_dir='+str(d)]
                ctl.execute(cmd,repo,work/'logs'/f'seed_{seed}.log',dict(os.environ),f'C hidden age {seed}')
                st=audit(lambda n:(d/n).read_bytes())
                ctl.save_archive(d,archive,{'experiment_hash':fingerprint,'stats':st})
        results[seed]=st
        rows.append(dict(seed=seed,correct_success=truth[seed]['success'],hidden_success=st['success'],correct_reward=truth[seed]['max_reward'],hidden_reward=st['max_reward'],steps=st['steps'],actual_drops=st['actual_missing_frames']))
        b=io.StringIO(); w=csv.DictWriter(b,fieldnames=rows[0]);w.writeheader();w.writerows(rows);ctl.atomic_text(out/'pairs.csv',b.getvalue())
        report={'complete':len(rows)==50,'n_pairs':len(rows),'correct_wins':sum(r['correct_success'] for r in rows),
         'hidden_wins':sum(r['hidden_success'] for r in rows),'mean_peak_reward':{k:sum(r[k] for r in rows)/len(rows) for k in ['correct_reward','hidden_reward']},
         'correct_minus_hidden':ctl.paired_delta(results,truth)}
        ctl.atomic_text(out/'summary.json',json.dumps(report,indent=2))
        print(f'{j+1}/50 saved; success={st["success"]}, drops={st["actual_missing_frames"]}',flush=True)
    with ZipFile(out/'PushT_AgeMasked_Tables.zip.tmp','w',ZIP_DEFLATED) as z:
        for f in ['spec.json','pairs.csv','summary.json']:z.write(out/f,f)
    (out/'PushT_AgeMasked_Tables.zip.tmp').replace(out/'PushT_AgeMasked_Tables.zip')
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':
    p=[Path(v).resolve() for v in sys.argv[1:]]
    p[-1].mkdir(parents=True,exist_ok=True)
    run(*p)
