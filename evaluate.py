"""Итоговые измерения для ноутбука. Все значения метрик хранятся в долях."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

from detector import classify, load_detector
from park import VARIANTS

NAMES = {"base": "Исходная", "leaky": "LeakyReLU", "kernel3": "Ядро 3 × 3", "half": "½ фильтров"}
MODELS = list(VARIANTS)


def metrics(labels, scores):
    y = np.asarray(labels)
    pred = np.asarray(scores) >= 0.5
    tp = int(np.sum(pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, accuracy=(tp+tn)/len(y),
                recall=tp/(tp+fn), fpr=fp/(tn+fp), precision=tp/max(tp+fp,1),
                f1=2*tp/(2*tp+fp+fn))


@torch.inference_mode()
def predict(model, matrix, device):
    scores = []
    model.to(device)
    for start in range(0, len(matrix), 32):
        x = torch.from_numpy(np.array(matrix[start:start+32])).to(device)
        scores.append(model(x).softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(scores)


def audit_data(train, test, matrix, out):
    # Контрольный классификатор знает только номер последней таблицы.
    rates = train.groupby("final_table").label.mean()
    table_scores = test.final_table.map(rates).fillna(train.label.mean())
    paired = test.sort_values(["block","label"])
    a, b = paired.iloc[::2], paired.iloc[1::2]
    assert np.array_equal(a.block.to_numpy(), b.block.to_numpy())
    same_features = 0
    for start in range(0, len(a), 100):
        x = matrix[a.index[start:start+100]]
        y = matrix[b.index[start:start+100]]
        same_features += int((x==y).all(axis=1).sum())
    stats = dict(test_pairs=len(a), same_bytes=int((a.sha256.to_numpy()==b.sha256.to_numpy()).sum()),
                 same_pixels=int((a.pixel_sha256.to_numpy()==b.pixel_sha256.to_numpy()).sum()),
                 same_input=same_features, table_only_accuracy=metrics(test.label,table_scores)["accuracy"])
    (out/"sample-checks.json").write_text(json.dumps(stats, indent=2)+"\n")


def paired_differences(test, out):
    # Вся группа соседних номеров попадает в повторную выборку целиком.
    groups = (test.block-1)//1000
    truth = test.label
    baseline = (test["base"] >= 0.5) == truth
    rng = np.random.default_rng(2026)
    counts = test.groupby(groups).size().to_numpy()
    sample = rng.integers(len(counts), size=(5000,len(counts)))
    result = []
    for name in MODELS[1:]:
        correct = (test[name] >= 0.5) == truth
        gain = correct.astype(int) - baseline.astype(int)
        sums = gain.groupby(groups).sum().to_numpy()
        draws = sums[sample].sum(1) / counts[sample].sum(1)
        low, high = np.quantile(draws,[0.025,0.975])
        result.append(dict(variant=name, delta=gain.mean(), low=low, high=high,
                           gains=(gain==1).sum(), losses=(gain==-1).sum(), groups=len(counts)))
    pd.DataFrame(result).to_csv(out/"paired-deltas.csv",index=False)


def table_effects(test, out):
    doubles = test[test.label == 1].copy()
    tables = loadmat("data/q_table_list.mat")["q_table"][:, 0]
    first = np.stack(tables[doubles.first_table.to_numpy()-1]).reshape(-1,64)
    last = np.stack(tables[doubles.final_table.to_numpy()-1]).reshape(-1,64)
    doubles["relation"] = np.select([(last==first).all(1), (last<=first).all(1), (last>=first).all(1)],
                                    ["equal","finer","coarser"], default="mixed")
    result = []
    for relation, rows in doubles.groupby("relation"):
        for name in MODELS:
            found = (rows[name]>=0.5)
            result.append(dict(relation=relation,variant=name,n=len(rows),tp=int(found.sum()),recall=found.mean()))
    pd.DataFrame(result).to_csv(out/"djpeg-tables.csv",index=False)


def external_tables(ucid, out):
    rows, detail = [], []
    doubles = ucid[ucid.label == 1]
    singles = ucid[ucid.label == 0]
    for name in MODELS:
        positives = (doubles[name] >= 0.5)
        for keys, group in doubles.groupby(["sampling","offset","q1","q2"]):
            mask = positives.loc[group.index]
            detail.append(dict(variant=name, sampling=keys[0],offset=keys[1],q1=keys[2],q2=keys[3],
                               n=len(mask), tp=int(mask.sum()), recall=mask.mean()))
        for offset, group in doubles.groupby("offset"):
            fpr = (singles[name]>=0.5).mean()
            p = positives.loc[group.index]
            rows.append(dict(variant=name,offset=offset,recall=p.mean(),fpr=fpr,
                             balanced=(p.mean()+1-fpr)/2, tp=int(p.sum()), positives=len(p),
                             fp=int((singles[name]>=.5).sum()), negatives=len(singles),
                             higher=p[group.q2>group.q1].mean(), equal=p[group.q2==group.q1].mean(),
                             lower=p[group.q2<group.q1].mean()))
    pd.DataFrame(rows).to_csv(out/"ucid-summary.csv",index=False)
    detail = pd.DataFrame(detail)
    detail.to_csv(out/"compression.csv",index=False)
    controls = []
    for name in MODELS:
        for (sampling,q2),rows in singles.groupby(["sampling","q2"]):
            controls.append(dict(variant=name,sampling=sampling,q2=q2,n=len(rows),
                                 fp=int((rows[name]>=.5).sum()),fpr=(rows[name]>=.5).mean()))
    pd.DataFrame(controls).to_csv(out/"ucid-controls.csv",index=False)
    sampling_rows = []
    for name in MODELS:
        for (sampling,offset), group in doubles.groupby(["sampling","offset"]):
            recall = (group[name]>=.5).mean()
            fpr = (singles.loc[singles.sampling==sampling,name]>=.5).mean()
            sampling_rows.append(dict(variant=name,sampling=sampling,offset=offset,
                                      recall=recall,fpr=fpr,balanced=(recall+1-fpr)/2))
    pd.DataFrame(sampling_rows).to_csv(out/"ucid-sampling.csv",index=False)
    return detail


def timing(test, paths, out):
    torch.set_num_threads(1)
    models = {name:load_detector(path) for name,path in paths.items()}
    pairs = test.block.drop_duplicates().sample(n=64, random_state=2026)
    photos = test[test.block.isin(pairs)].path.to_numpy()
    rng = np.random.default_rng(2026)
    for model in models.values():
        for path in photos[:8]:
            classify(path,model)
    rows = []
    for rep in range(3):
        for path in rng.permutation(photos):
            for name in rng.permutation(MODELS):
                start = perf_counter_ns()
                classify(path,models[name])
                rows.append((name,path,rep,(perf_counter_ns()-start)/1e6))
    raw = pd.DataFrame(rows,columns=["variant","path","repeat","ms"])
    raw.to_csv(out/"timing.csv.gz",index=False)
    stats = raw.groupby("variant").ms.agg(n="size",median_ms="median",p95_ms=lambda s:s.quantile(.95))
    stats.to_csv(out/"latency.csv")
    return stats


def new_process_timing(test, paths, out):
    # Каждый вызов включает запуск Python, загрузку библиотек и весов и один JPEG.
    rng = np.random.default_rng(2026)
    rows = []
    for path in test.path.sample(7, random_state=2026):
        for name in rng.permutation(MODELS):
            command = [sys.executable, "detector.py", path, "--weights", str(paths[name])]
            start = perf_counter_ns()
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            seconds = (perf_counter_ns()-start)/1e9
            rows.append((name,path,seconds))
    raw = pd.DataFrame(rows,columns=["variant","path","seconds"])
    raw.to_csv(out/"cli-startup-raw.csv",index=False)
    result = raw.groupby("variant").seconds.median().rename("process_s")
    result.to_csv(out/"cli-startup.csv")
    return result


def charts(out, detail, winner, summary):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    history = pd.read_csv(out/"epochs.csv")
    fig, axes = plt.subplots(2,2,figsize=(8.4,5.4),sharex=True,sharey=True,layout="constrained")
    for ax,name in zip(axes.flat,MODELS):
        for (seed,g),color in zip(history[history.variant==name].groupby("seed"),["#176179","#aa5827"]):
            ax.plot(g.epoch,g.train_loss,ls=":",color=color,alpha=.8)
            ax.plot(g.epoch,g.val_loss,color=color,label=str(seed))
            b = g.loc[g.val_loss.idxmin()]
            ax.scatter(b.epoch,b.val_loss,s=22,color=color)
        ax.set(title=NAMES[name],ylabel="Кросс-энтропия",xlabel="Эпоха")
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=.16, which="both")
    axes[0,0].legend(title="Инициализация",fontsize=8)
    fig.savefig(out/"learning.png",dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(8.0,3.55),layout="constrained",sharey=True)
    for ax,off in zip(axes,[0,4]):
        rows=detail[(detail.variant==winner)&(detail.offset==off)]
        matrix=rows.groupby(["q1","q2"]).recall.mean().unstack()*100
        im=ax.imshow(matrix,vmin=0,vmax=100,cmap="Blues")
        ax.set(xticks=range(5),xticklabels=matrix.columns, yticks=range(5),yticklabels=matrix.index,
               xlabel="Качество второго сжатия Q₂", title="Сетки совпадают" if off==0 else "Сдвиг на (4, 4) пикселя")
        for i in range(5):
            for j in range(5):
                v=matrix.iloc[i,j]
                ax.text(j,i,f"{v:.1f}".replace(".",","),ha="center",va="center",fontsize=9,
                        color="white" if v>58 else "#172634")
    axes[0].set_ylabel("Качество первого сжатия Q₁")
    fig.colorbar(im,ax=axes,label="Обнаружено, %",shrink=.82)
    fig.savefig(out/"compression.png",dpi=190)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(8.5,3.0),layout="constrained")
    for ax,col,label,mul in [(axes[0],"accuracy","Верные ответы, %",100),(axes[1],"median_ms","Время, мс",1)]:
        frame=summary.set_index("variant").loc[MODELS]
        values=frame[col].to_numpy()*mul
        bars=ax.barh([NAMES[n] for n in MODELS],values,color=["#296780" if n==winner else "#82959d" for n in MODELS])
        ax.bar_label(bars,labels=[f"{v:.2f}".replace(".",",") for v in values],padding=3,fontsize=9)
        ax.set_xlabel(label)
        ax.set_xlim(0,max(values)*1.22)
        ax.invert_yaxis()
    fig.savefig(out/"quality-speed.png",dpi=180)
    plt.close(fig)


def evaluate(manifest, test, matrix, best, selected, winner, out, runs, device):
    assert len(matrix) == len(manifest)
    paths = {v:runs/f"{v}-{int(selected.loc[v,'seed'])}.pt" for v in MODELS}
    output = Path("weights/park")
    output.mkdir(exist_ok=True)
    target=output/paths[winner].name
    draft = target.with_suffix(".tmp")
    shutil.copyfile(paths[winner], draft)
    draft.replace(target)
    choice=dict(file=f"park/{target.name}", variant=winner, seed=int(selected.loc[winner,"seed"]),
                epoch=int(selected.loc[winner,"epoch"]), criterion="mean minimum validation cross-entropy",
                sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    choice_path = Path("weights/choice.json")
    choice_path.with_suffix(".tmp").write_text(json.dumps(choice, indent=2)+"\n")
    choice_path.with_suffix(".tmp").replace(choice_path)
    sample = pd.read_csv(out/"sample.csv.gz")
    audit_data(sample[sample.split=="train"], test, matrix, out)
    test = test.copy()
    test_x = matrix[test.index]
    raw = test[["block","path","label","first_table","final_table"]].copy()
    ucid = pd.read_csv("data/ucid.csv")
    external = np.load("data/park-ucid.npy",mmap_mode="r")
    assert len(ucid)==len(external)==33000 and ucid.photo.nunique()==300
    assert len(ucid.drop_duplicates()) == 33000
    all_metrics=[]
    for row in best.itertuples():
        name,seed=row.variant,int(row.seed)
        model = load_detector(runs/f"{name}-{seed}.pt")
        scores=predict(model,test_x,device)
        raw[f"{name}_{seed}"]=scores
        keep=seed==int(selected.loc[name,"seed"])
        all_metrics.append(dict(variant=name,seed=seed,selected=keep,epoch=row.epoch,
                                parameters=sum(p.numel() for p in model.parameters()),**metrics(test.label,scores)))
        if keep:
            test[name]=scores
            ucid[name]=predict(model,external,device)
        del model
    raw.to_csv(out/"test-predictions.csv.gz",index=False)
    all_metrics=pd.DataFrame(all_metrics)
    all_metrics.to_csv(out/"test-runs.csv",index=False)
    paired_differences(test,out)
    table_effects(test,out)
    ucid.to_csv(out/"ucid-predictions.csv.gz",index=False)
    detail=external_tables(ucid,out)
    speed=timing(test,paths,out)
    speed=speed.join(new_process_timing(test,paths,out))
    summary=all_metrics[all_metrics.selected].merge(speed,left_on="variant",right_index=True)
    summary.to_csv(out/"comparison.csv",index=False)
    charts(out,detail,winner,summary)
    print("Разности доли верных ответов относительно исходной сети:")
    print(pd.read_csv(out/"paired-deltas.csv").to_string(index=False))
    tables = pd.read_csv(out/"djpeg-tables.csv")
    print("Полнота по соотношению таблиц DJPEG, доли:")
    print(tables.pivot(index="relation",columns="variant",values="recall").round(3))
    return summary
