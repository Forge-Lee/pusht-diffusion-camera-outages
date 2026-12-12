"""Run matched B/C training and only Fixed-60 rollouts for new training seeds."""
import csv, io, json, os, shutil, sys, subprocess
from pathlib import Path
from zipfile import ZipFile
import run_colab_experiments as ctl
from run_c_experiments import audit_c

def dump(p,obj): ctl.atomic_text(p,json.dumps(obj,indent=2,allow_nan=False)+"\n")
def csvout(p,rows):
    if rows:
        f=io.StringIO(); w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); ctl.atomic_text(p,f.getvalue())
def main(assets,training,root,out,seeds):
    from math import isfinite
    h=Path(__file__).resolve().parent
    repo=assets/"lerobot_repo"
    runtime=ctl.runtime_info("cuda")
    if "T4" not in (runtime["gpu"] or ""): raise RuntimeError(f"Select T4 (received {runtime['gpu']}).")
    code={p.relative_to(h).as_posix():ctl.digest_file(p) for p in sorted(h.rglob("*.py"))}
    for seed in seeds:
        if seed not in (3002,3003): raise ValueError(seed)
        dst=out/str(seed); work=root/str(seed); work.mkdir(parents=True,exist_ok=True)
        models={}; records={}
        for arm in ("B","C"):
            run=dst/arm
            subprocess.run([sys.executable,str(h/"train_pair.py"),"--arm",arm,"--training-seed",str(seed),"--ab-assets",str(assets),"--training-assets",str(training),"--persistent",str(run),"--work",str(work/("train_"+arm)),"--device","cuda"],cwd=repo,check=True)
            source=run/(arm+"_pretrained_model")
            record=json.loads((source/"training_complete.json").read_text())
            assert (record["arm"],record["training_seed"],record["updates"])==(arm,seed,1000)
            records[arm]=record
            loc=work/("evalmodel_"+arm);loc.mkdir(exist_ok=True)
            for p in source.iterdir():
                if p.is_file() and (not (loc/p.name).is_file() or ctl.digest_file(loc/p.name)!=ctl.digest_file(p)):
                    shutil.copy2(p,loc/p.name)
            if ctl.digest_file(loc/"model.safetensors")!=record["weights_sha256"]: raise ValueError("Model copy mismatch")
            cfg=json.loads((loc/"config.json").read_text())
            if ((cfg.get("num_inference_steps") or cfg["num_train_timesteps"]),cfg["n_action_steps"],cfg["n_obs_steps"]) != (100,8,2):raise ValueError("Evaluation settings changed")
            models[arm]=loc
            shutil.rmtree(work/("train_"+arm),ignore_errors=True)
        if (records["B"]["sample_order_sha256"]!=records["C"]["sample_order_sha256"] or
            records["B"]["augmentation"]["episodes"]!=records["C"]["augmentation"]["episodes"]):
            raise RuntimeError("B/C data order or RGB masks differ; stopped before paid rollouts.")
        spec={"seed":seed,"eval_seeds":list(range(2000,2050)),"start":16,"length":60,"horizon":300,
              "runtime":runtime,"code":code,"training_hashes":{a:r["training_hash"] for a,r in records.items()},
              "weights":{a:r["weights_sha256"] for a,r in records.items()},"sample_order":records["B"]["sample_order_sha256"]}
        fingerprint=ctl.digest_object(spec)
        meta=dst/"evaluation_spec.json"
        if meta.exists() and json.loads(meta.read_text())!=spec:raise RuntimeError("Evaluation spec changed; keep the original settings.")
        dump(meta,spec)
        stats={"B":{},"C":{}}
        for env_seed in spec["eval_seeds"]:
            for arm in ("B","C"):
                dest=dst/"episodes"/arm/f"{env_seed}.zip"; lab=f"train={seed} {arm} env={env_seed}"
                prior=ctl.load_archive(dest,fingerprint,arm,"fixed60",env_seed)
                if prior is None:
                    d=work/"episode";shutil.rmtree(d,ignore_errors=True)
                    script="eval_c.py" if arm=="C" else "run_fixed_outage.py"
                    cmd=[sys.executable,str(h/script),"--condition=fixed","--outage-start=16","--outage-length=60","--policy.path="+str(models[arm]),"--env.type=pusht","--env.episode_length=300","--eval.n_episodes=1","--eval.batch_size=1","--eval.use_async_envs=false","--device=cuda","--use_amp=false",f"--seed={env_seed}","--output_dir="+str(d)]
                    log=work/"logs"/arm/f"{env_seed}.log"
                    try:
                        ctl.execute(cmd,repo,log,dict(os.environ),lab)
                        read=lambda name:(d/name).read_bytes()
                        prior=audit_c(read,"fixed60",env_seed) if arm=="C" else ctl.audit_result(read,arm,"fixed60",env_seed)
                        shutil.copy2(log,d/"console.log")
                        ctl.save_archive(d,dest,{"stats":prior[0],"experiment_hash":fingerprint})
                    except BaseException:
                        if log.is_file():ctl.atomic_text(dst/"failure_logs"/arm/f"{env_seed}.log",log.read_text(errors="replace"))
                        raise
                    print("[saved to Drive]",lab,flush=True)
                else:
                    if arm=="C":
                        with ZipFile(dest) as z: prior=audit_c(z.read,"fixed60",env_seed)
                    print("[resume]",lab,flush=True)
                stats[arm][env_seed]=prior[0]
            n=len(stats["B"]); delta=ctl.paired_delta(stats["B"],stats["C"])
            rows=[dict(train_seed=seed,**r) for a in ("B","C") for r in stats[a].values()]
            csvout(dst/"per_episode.csv",rows)
            report={"train_seed":seed,"status":"complete" if n==50 else "partial","n_pairs":n,
                "B_success":sum(r["success"] for r in stats["B"].values()),"C_success":sum(r["success"] for r in stats["C"].values()),
                "mean_peak_reward":{a:sum(r["max_reward"] for r in b.values())/n for a,b in stats.items()},
                "paired_C_minus_B":delta}
            dump(dst/"summary.json",report)
            print(f"[{seed}] {n}/50 pairs",flush=True)
    # Summarize only verified new pairs. Historical 3001 was evaluated separately.
    summaries=[json.loads((out/str(seed)/"summary.json").read_text()) for seed in seeds]
    csvout(out/"training_seed_comparison.csv",[{"train_seed":r["train_seed"],"n_pairs":r["n_pairs"],"B_success":r["B_success"],"C_success":r["C_success"],"C_minus_B_pp":r["paired_C_minus_B"]["change_pp"]} for r in summaries])
    print("DONE:",out/"training_seed_comparison.csv",flush=True)
if __name__=="__main__":
    main(*(Path(a).resolve() for a in sys.argv[1:5]),[int(x) for x in sys.argv[5:]])
